// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-fold-broadcast-into-attention))" --split-input-file %s | FileCheck %s

#bcast_in = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#bcast_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// Decode: 8 query heads read key and value heads repeated from 4. The heads
// split into 4 key-value heads of 2 query heads each, which share the key and
// value rows.
util.func public @repeated_key_value_decode(%q: tensor<8x256xf32>, %k: tensor<4x?x256xf32>, %v: tensor<4x?x256xf32>, %mask: tensor<?xi1>) -> tensor<8x256xf32> {
  %c1 = arith.constant 1 : index
  %n = tensor.dim %k, %c1 : tensor<4x?x256xf32>
  %empty = tensor.empty(%n) : tensor<4x2x?x256xf32>
  %kb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%k : tensor<4x?x256xf32>) outs(%empty : tensor<4x2x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x256xf32>
  %vb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%v : tensor<4x?x256xf32>) outs(%empty : tensor<4x2x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x256xf32>
  %kc = tensor.collapse_shape %kb [[0, 1], [2], [3]] : tensor<4x2x?x256xf32> into tensor<8x?x256xf32>
  %vc = tensor.collapse_shape %vb [[0, 1], [2], [3]] : tensor<4x2x?x256xf32> into tensor<8x?x256xf32>
  %scale = arith.constant 0.0625 : f32
  %init = tensor.empty() : tensor<8x256xf32>
  %result = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>,
      affine_map<(d0, d1, d2, d3) -> ()>,
      affine_map<(d0, d1, d2, d3) -> (d3)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1)>]>
      ins(%q, %kc, %vc, %scale, %mask : tensor<8x256xf32>, tensor<8x?x256xf32>, tensor<8x?x256xf32>, f32, tensor<?xi1>)
      outs(%init : tensor<8x256xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<8x256xf32>
  util.return %result : tensor<8x256xf32>
}
//   CHECK-DAG: #[[$Q:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>
//   CHECK-DAG: #[[$K:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>
//   CHECK-DAG: #[[$V:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d2)>
//   CHECK-DAG: #[[$O:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// CHECK-LABEL: util.func public @repeated_key_value_decode
//  CHECK-SAME:   %[[Q:[a-zA-Z0-9]+]]: tensor<8x256xf32>, %[[K:[a-zA-Z0-9]+]]: tensor<4x?x256xf32>, %[[V:[a-zA-Z0-9]+]]: tensor<4x?x256xf32>
//   CHECK-NOT:   linalg.generic
//       CHECK:   %[[QE:.+]] = tensor.expand_shape %[[Q]] {{\[}}[0, 1], [2]] output_shape [4, 2, 256]
//       CHECK:   %[[ATTN:.+]] = iree_linalg_ext.attention
//  CHECK-SAME:     indexing_maps = [#[[$Q]], #[[$K]], #[[$V]], {{.+}}, {{.+}}, #[[$O]]]
//  CHECK-SAME:     ins(%[[QE]], %[[K]], %[[V]],
//  CHECK-SAME:     outs(%{{.+}} : tensor<4x2x256xf32>)
//       CHECK:   %[[R:.+]] = tensor.collapse_shape %[[ATTN]] {{\[}}[0, 1], [2]] : tensor<4x2x256xf32> into tensor<8x256xf32>
//       CHECK:   util.return %[[R]]

// -----

#bcast_in = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#bcast_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// Prefill: each query head keeps its query rows, and the repeated heads
// join them as rows that share the key and value.
util.func public @repeated_key_value_prefill(%q: tensor<8x?x64xf32>, %k: tensor<4x?x64xf32>, %v: tensor<4x?x64xf32>) -> tensor<8x?x64xf32> {
  %c1 = arith.constant 1 : index
  %n = tensor.dim %k, %c1 : tensor<4x?x64xf32>
  %m = tensor.dim %q, %c1 : tensor<8x?x64xf32>
  %empty = tensor.empty(%n) : tensor<4x2x?x64xf32>
  %kb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%k : tensor<4x?x64xf32>) outs(%empty : tensor<4x2x?x64xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x64xf32>
  %vb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%v : tensor<4x?x64xf32>) outs(%empty : tensor<4x2x?x64xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x64xf32>
  %kc = tensor.collapse_shape %kb [[0, 1], [2], [3]] : tensor<4x2x?x64xf32> into tensor<8x?x64xf32>
  %vc = tensor.collapse_shape %vb [[0, 1], [2], [3]] : tensor<4x2x?x64xf32> into tensor<8x?x64xf32>
  %scale = arith.constant 0.125 : f32
  %init = tensor.empty(%m) : tensor<8x?x64xf32>
  %result = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d2)>,
      affine_map<(d0, d1, d2, d3, d4) -> ()>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>]>
      ins(%q, %kc, %vc, %scale : tensor<8x?x64xf32>, tensor<8x?x64xf32>, tensor<8x?x64xf32>, f32)
      outs(%init : tensor<8x?x64xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<8x?x64xf32>
  util.return %result : tensor<8x?x64xf32>
}
// CHECK-LABEL: util.func public @repeated_key_value_prefill
//  CHECK-SAME:   %[[Q:[a-zA-Z0-9]+]]: tensor<8x?x64xf32>, %[[K:[a-zA-Z0-9]+]]: tensor<4x?x64xf32>, %[[V:[a-zA-Z0-9]+]]: tensor<4x?x64xf32>
//   CHECK-NOT:   linalg.generic
//       CHECK:   %[[QE:.+]] = tensor.expand_shape %[[Q]] {{\[}}[0, 1], [2], [3]]
//       CHECK:   iree_linalg_ext.attention
//  CHECK-SAME:     ins(%[[QE]], %[[K]], %[[V]],
//  CHECK-SAME:     outs(%{{.+}} : tensor<4x2x?x64xf32>)

// -----

#bcast_in = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#bcast_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// Already split heads: the broadcasts fold into the key and value maps without
// any reshape.
util.func public @repeated_key_value_split_heads(%q: tensor<4x2x256xf32>, %k: tensor<4x?x256xf32>, %v: tensor<4x?x256xf32>) -> tensor<4x2x256xf32> {
  %c1 = arith.constant 1 : index
  %n = tensor.dim %k, %c1 : tensor<4x?x256xf32>
  %empty = tensor.empty(%n) : tensor<4x2x?x256xf32>
  %kb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%k : tensor<4x?x256xf32>) outs(%empty : tensor<4x2x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x256xf32>
  %vb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%v : tensor<4x?x256xf32>) outs(%empty : tensor<4x2x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x256xf32>
  %scale = arith.constant 0.0625 : f32
  %init = tensor.empty() : tensor<4x2x256xf32>
  %result = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4, d2)>,
      affine_map<(d0, d1, d2, d3, d4) -> ()>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>]>
      ins(%q, %kb, %vb, %scale : tensor<4x2x256xf32>, tensor<4x2x?x256xf32>, tensor<4x2x?x256xf32>, f32)
      outs(%init : tensor<4x2x256xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<4x2x256xf32>
  util.return %result : tensor<4x2x256xf32>
}
//   CHECK-DAG: #[[$K:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>
//   CHECK-DAG: #[[$V:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d2)>
// CHECK-LABEL: util.func public @repeated_key_value_split_heads
//  CHECK-SAME:   %[[Q:[a-zA-Z0-9]+]]: tensor<4x2x256xf32>, %[[K:[a-zA-Z0-9]+]]: tensor<4x?x256xf32>, %[[V:[a-zA-Z0-9]+]]: tensor<4x?x256xf32>
//   CHECK-NOT:   linalg.generic
//       CHECK:   iree_linalg_ext.attention
//  CHECK-SAME:     indexing_maps = [{{.+}}, #[[$K]], #[[$V]],
//  CHECK-SAME:     ins(%[[Q]], %[[K]], %[[V]],

// -----

#bcast_in = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#bcast_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// Only the key is repeated; every query head reads its own value head, so the
// heads cannot share key and value rows.
util.func public @negative_repeated_key_only(%q: tensor<8x256xf32>, %k: tensor<4x?x256xf32>, %v: tensor<8x?x256xf32>) -> tensor<8x256xf32> {
  %c1 = arith.constant 1 : index
  %n = tensor.dim %k, %c1 : tensor<4x?x256xf32>
  %empty = tensor.empty(%n) : tensor<4x2x?x256xf32>
  %kb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%k : tensor<4x?x256xf32>) outs(%empty : tensor<4x2x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x256xf32>
  %kc = tensor.collapse_shape %kb [[0, 1], [2], [3]] : tensor<4x2x?x256xf32> into tensor<8x?x256xf32>
  %scale = arith.constant 0.0625 : f32
  %init = tensor.empty() : tensor<8x256xf32>
  %result = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>,
      affine_map<(d0, d1, d2, d3) -> ()>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1)>]>
      ins(%q, %kc, %v, %scale : tensor<8x256xf32>, tensor<8x?x256xf32>, tensor<8x?x256xf32>, f32)
      outs(%init : tensor<8x256xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<8x256xf32>
  util.return %result : tensor<8x256xf32>
}
// CHECK-LABEL: util.func public @negative_repeated_key_only
//   CHECK-NOT:   tensor.expand_shape
//       CHECK:   %[[KC:.+]] = tensor.collapse_shape
//       CHECK:   iree_linalg_ext.attention
//  CHECK-SAME:     ins(%{{.+}}, %[[KC]], %{{.+}},
//  CHECK-SAME:     outs(%{{.+}} : tensor<8x256xf32>)

// -----

#bcast_in = affine_map<(d0, d1, d2) -> (d0, d2)>
#bcast_out = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// The key and value are broadcast along the key sequence, not along heads:
// folding would leave a key dimension that no key indexes.
util.func public @negative_broadcast_along_keys(%q: tensor<8x256xf32>, %k: tensor<8x256xf32>, %v: tensor<8x256xf32>, %n: index) -> tensor<8x256xf32> {
  %empty = tensor.empty(%n) : tensor<8x?x256xf32>
  %kb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel"]} ins(%k : tensor<8x256xf32>) outs(%empty : tensor<8x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<8x?x256xf32>
  %vb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel"]} ins(%v : tensor<8x256xf32>) outs(%empty : tensor<8x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<8x?x256xf32>
  %scale = arith.constant 0.0625 : f32
  %init = tensor.empty() : tensor<8x256xf32>
  %result = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>,
      affine_map<(d0, d1, d2, d3) -> ()>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1)>]>
      ins(%q, %kb, %vb, %scale : tensor<8x256xf32>, tensor<8x?x256xf32>, tensor<8x?x256xf32>, f32)
      outs(%init : tensor<8x256xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<8x256xf32>
  util.return %result : tensor<8x256xf32>
}
// CHECK-LABEL: util.func public @negative_broadcast_along_keys
//   CHECK-NOT:   tensor.expand_shape
//       CHECK:   %[[KB:.+]] = linalg.generic
//       CHECK:   %[[VB:.+]] = linalg.generic
//       CHECK:   iree_linalg_ext.attention
//  CHECK-SAME:     ins(%{{.+}}, %[[KB]], %[[VB]],

// -----

#bcast_in = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#bcast_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#bcast_in_t = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>

// The key repeats each key-value head for consecutive query heads, while the
// value repeats the whole set of heads: the query heads pair with different
// key and value heads, so there is no common grouping.
util.func public @negative_differently_repeated_key_value(%q: tensor<8x256xf32>, %k: tensor<4x?x256xf32>, %v: tensor<4x?x256xf32>) -> tensor<8x256xf32> {
  %c1 = arith.constant 1 : index
  %n = tensor.dim %k, %c1 : tensor<4x?x256xf32>
  %empty = tensor.empty(%n) : tensor<4x2x?x256xf32>
  %empty_t = tensor.empty(%n) : tensor<2x4x?x256xf32>
  %kb = linalg.generic {indexing_maps = [#bcast_in, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%k : tensor<4x?x256xf32>) outs(%empty : tensor<4x2x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x2x?x256xf32>
  %vb = linalg.generic {indexing_maps = [#bcast_in_t, #bcast_out], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%v : tensor<4x?x256xf32>) outs(%empty_t : tensor<2x4x?x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<2x4x?x256xf32>
  %kc = tensor.collapse_shape %kb [[0, 1], [2], [3]] : tensor<4x2x?x256xf32> into tensor<8x?x256xf32>
  %vc = tensor.collapse_shape %vb [[0, 1], [2], [3]] : tensor<2x4x?x256xf32> into tensor<8x?x256xf32>
  %scale = arith.constant 0.0625 : f32
  %init = tensor.empty() : tensor<8x256xf32>
  %result = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>,
      affine_map<(d0, d1, d2, d3) -> ()>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1)>]>
      ins(%q, %kc, %vc, %scale : tensor<8x256xf32>, tensor<8x?x256xf32>, tensor<8x?x256xf32>, f32)
      outs(%init : tensor<8x256xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<8x256xf32>
  util.return %result : tensor<8x256xf32>
}
// CHECK-LABEL: util.func public @negative_differently_repeated_key_value
//   CHECK-NOT:   tensor.expand_shape
//       CHECK:   iree_linalg_ext.attention
//  CHECK-SAME:     tensor<8x?x256xf32>, tensor<8x?x256xf32>
//  CHECK-SAME:     outs(%{{.+}} : tensor<8x256xf32>)
