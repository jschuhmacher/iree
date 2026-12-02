// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Folds key and value broadcasts into the indexing maps of attention, so that
// attention whose key and value heads were repeated for each query head
// becomes grouped-query attention over the unrepeated heads.
//
// Frontends often repeat key and value heads before attention instead of
// expressing grouped-query attention, for example:
//
//   %kb = broadcast %k : 4x?x256 -> 4x2x?x256
//   %kc = collapse_shape %kb [[0, 1], [2], [3]] : 4x2x?x256 -> 8x?x256
//   (the same for %v)
//   %r = attention ins(%q, %kc, %vc : 8x1x256, 8x?x256, 8x?x256)
//
// First the collapse is propagated by expanding the head dimension of the
// attention into its 4 key-value heads and 2 query heads per key-value head.
// Then each broadcast folds into the key or value map, which drops the query
// head dimension:
//
//   %qe = expand_shape %q : 8x1x256 -> 4x2x1x256
//   %r = attention ins(%qe, %k, %v : 4x2x1x256, 4x?x256, 4x?x256)
//
// Every query head of a group then reads the same key and value elements, so
// the attention kernel can share them instead of reading a copy per query head.

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Transforms.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/IndexingUtils.h"
#include "iree/compiler/GlobalOptimization/Passes.h"
#include "iree/compiler/GlobalOptimization/Utils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::GlobalOptimization {

#define GEN_PASS_DEF_FOLDBROADCASTINTOATTENTIONPASS
#include "iree/compiler/GlobalOptimization/Passes.h.inc"

using IREE::LinalgExt::AttentionOp;
using IREE::LinalgExt::AttentionOpDetail;

namespace {

/// Returns the iteration dims that an operand read through `operandMap`
/// indexes, but no longer does once it reads `broadcast`'s source instead.
static llvm::SmallSetVector<int64_t, 4>
getBroadcastDims(AffineMap operandMap, const BroadcastProducer &broadcast) {
  AffineMap foldedMap = broadcast.map.compose(operandMap);
  llvm::SmallSetVector<int64_t, 4> dims;
  for (AffineExpr expr : operandMap.getResults()) {
    auto dimExpr = dyn_cast<AffineDimExpr>(expr);
    if (dimExpr && !foldedMap.isFunctionOfDim(dimExpr.getPosition())) {
      dims.insert(dimExpr.getPosition());
    }
  }
  return dims;
}

/// Returns true if the key and value of `attentionOp` are broadcasts that
/// repeat them along the same batch dims, which every query and output
/// element indexes. Folding such broadcasts turns those dims into query rows
/// that share each key and value element.
static bool hasRepeatedKeyValue(AttentionOp attentionOp,
                                const BroadcastProducer &key,
                                const BroadcastProducer &value) {
  llvm::SmallSetVector<int64_t, 4> keyDims =
      getBroadcastDims(attentionOp.getKeyMap(), key);
  if (keyDims.empty() ||
      keyDims != getBroadcastDims(attentionOp.getValueMap(), value)) {
    return false;
  }
  FailureOr<AttentionOpDetail> opInfo = AttentionOpDetail::get(
      attentionOp.getQueryMap(), attentionOp.getKeyMap(),
      attentionOp.getValueMap(), attentionOp.getOutputMap());
  if (failed(opInfo)) {
    return false;
  }
  return llvm::all_of(keyDims, [&](int64_t dim) {
    return llvm::is_contained(opInfo->getBatchDims(), dim);
  });
}

/// Folds broadcasts that repeat the key and value of an attention op along
/// its batch dims into the key and value maps. The broadcast dims become query
/// rows: they index the query and the output, but not the key and value.
struct FoldRepeatedKeyValueIntoAttention final
    : OpRewritePattern<AttentionOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(AttentionOp attentionOp,
                                PatternRewriter &rewriter) const override {
    if (!attentionOp.hasPureTensorSemantics()) {
      return rewriter.notifyMatchFailure(attentionOp, "not on tensors");
    }
    FailureOr<BroadcastProducer> key =
        matchBroadcastProducer(attentionOp.getKey());
    FailureOr<BroadcastProducer> value =
        matchBroadcastProducer(attentionOp.getValue());
    if (failed(key) || failed(value) ||
        !hasRepeatedKeyValue(attentionOp, *key, *value)) {
      return rewriter.notifyMatchFailure(
          attentionOp, "key and value are not repeated along batch dims");
    }
    SmallVector<AffineMap> maps = attentionOp.getIndexingMapsArray();
    maps[1] = key->map.compose(maps[1]);
    maps[2] = value->map.compose(maps[2]);
    if (failed(AttentionOpDetail::get(maps[0], maps[1], maps[2],
                                      maps[attentionOp.getNumDpsInputs()]))) {
      return rewriter.notifyMatchFailure(attentionOp,
                                         "folded maps are not attention");
    }
    rewriter.modifyOpInPlace(attentionOp, [&] {
      attentionOp.getKeyMutable().assign(key->source);
      attentionOp.getValueMutable().assign(value->source);
      attentionOp.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(maps));
    });
    return success();
  }
};

/// A key or value collapsed from a broadcast that repeats it within a
/// collapsed dim.
struct CollapsedBroadcast {
  tensor::CollapseShapeOp collapseOp;
  // Dims of the collapse source that the broadcast introduced.
  llvm::SmallBitVector broadcastDims;
};

/// Matches `value` as a collapse of a broadcast that merges at least one
/// broadcast dim into another dim.
static std::optional<CollapsedBroadcast> matchCollapsedBroadcast(Value value) {
  auto collapseOp = value.getDefiningOp<tensor::CollapseShapeOp>();
  if (!collapseOp) {
    return std::nullopt;
  }
  FailureOr<BroadcastProducer> broadcast =
      matchBroadcastProducer(collapseOp.getSrc());
  if (failed(broadcast)) {
    return std::nullopt;
  }
  // The broadcast map takes collapse source indices to broadcast source
  // indices; a source dim it does not use is a broadcast dim.
  int64_t rank = collapseOp.getSrcType().getRank();
  llvm::SmallBitVector broadcastDims(rank);
  for (int64_t dim : llvm::seq<int64_t>(rank)) {
    broadcastDims[dim] = !broadcast->map.isFunctionOfDim(dim);
  }
  bool mergesBroadcastDim = llvm::any_of(
      collapseOp.getReassociationIndices(),
      [&](const ReassociationIndices &group) {
        return group.size() > 1 && llvm::any_of(group, [&](int64_t dim) {
                 return broadcastDims.test(dim);
               });
      });
  if (!mergesBroadcastDim) {
    return std::nullopt;
  }
  return CollapsedBroadcast{collapseOp, std::move(broadcastDims)};
}

/// Returns true if `operand` is the key or value of an attention op, and both
/// are collapsed the same way from broadcasts that repeat them along the same
/// dims. Expanding the attention through such a collapse exposes the
/// broadcasts to the fold above; when the key and value are repeated
/// differently, no fold follows, so the attention is left as it is.
static bool isCollapsedRepeatedKeyValue(OpOperand *operand) {
  auto attentionOp = dyn_cast<AttentionOp>(operand->getOwner());
  if (!attentionOp || (operand->get() != attentionOp.getKey() &&
                       operand->get() != attentionOp.getValue())) {
    return false;
  }
  std::optional<CollapsedBroadcast> key =
      matchCollapsedBroadcast(attentionOp.getKey());
  std::optional<CollapsedBroadcast> value =
      matchCollapsedBroadcast(attentionOp.getValue());
  return key && value &&
         key->collapseOp.getReassociationIndices() ==
             value->collapseOp.getReassociationIndices() &&
         key->collapseOp.getSrcType().getShape() ==
             value->collapseOp.getSrcType().getShape() &&
         key->broadcastDims == value->broadcastDims;
}

struct FoldBroadcastIntoAttentionPass final
    : impl::FoldBroadcastIntoAttentionPassBase<FoldBroadcastIntoAttentionPass> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    IREE::LinalgExt::populateFoldReshapeOpsByExpansionPatterns(
        patterns, isCollapsedRepeatedKeyValue);
    patterns.add<FoldRepeatedKeyValueIntoAttention>(context);
    tensor::ExpandShapeOp::getCanonicalizationPatterns(patterns, context);
    tensor::CollapseShapeOp::getCanonicalizationPatterns(patterns, context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::GlobalOptimization
