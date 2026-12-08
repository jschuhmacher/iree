// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-codegen-drop-vector-unit-dims))" %s | FileCheck %s

// The leading unit dimension of the accumulator is iteration dimension d1, not
// d0. Casting it away must drop d1 from the mask, which spans the iteration
// space, as well as from the contraction.

func.func @masked_contract_acc_unit_dim_not_first(
    %lhs: vector<1x8xf32>, %rhs: vector<4x8xf32>, %acc: vector<1x4xf32>,
    %mask: vector<4x1x8xi1>) -> vector<1x4xf32> {
  %0 = vector.mask %mask {
    vector.contract {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d0)>],
      iterator_types = ["parallel", "parallel", "reduction"],
      kind = #vector.kind<add>} %lhs, %rhs, %acc
      : vector<1x8xf32>, vector<4x8xf32> into vector<1x4xf32>
  } : vector<4x1x8xi1> -> vector<1x4xf32>
  return %0 : vector<1x4xf32>
}
// CHECK-LABEL: func.func @masked_contract_acc_unit_dim_not_first
//       CHECK:   %[[MASK:.+]] = vector.shape_cast %{{.+}} to vector<4x8xi1>
//       CHECK:   vector.mask %[[MASK]] {
//  CHECK-NEXT:     vector.contract
//  CHECK-SAME:       : vector<8xf32>, vector<4x8xf32> into vector<4xf32>
//  CHECK-NEXT:   } : vector<4x8xi1> -> vector<4xf32>

// -----

// The leading unit dimension of the accumulator is already iteration
// dimension d0, so the mask keeps its order.

func.func @masked_contract_acc_unit_dim_first(
    %lhs: vector<1x8xf32>, %rhs: vector<4x8xf32>, %acc: vector<1x4xf32>,
    %mask: vector<1x4x8xi1>) -> vector<1x4xf32> {
  %0 = vector.mask %mask {
    vector.contract {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel", "reduction"],
      kind = #vector.kind<add>} %lhs, %rhs, %acc
      : vector<1x8xf32>, vector<4x8xf32> into vector<1x4xf32>
  } : vector<1x4x8xi1> -> vector<1x4xf32>
  return %0 : vector<1x4xf32>
}
// CHECK-LABEL: func.func @masked_contract_acc_unit_dim_first
//   CHECK-NOT:   vector.transpose
//       CHECK:   %[[MASK:.+]] = vector.shape_cast %{{.+}} : vector<1x4x8xi1> to vector<4x8xi1>
//       CHECK:   vector.mask %[[MASK]] {
//  CHECK-NEXT:     vector.contract
//  CHECK-SAME:       : vector<8xf32>, vector<4x8xf32> into vector<4xf32>
//  CHECK-NEXT:   } : vector<4x8xi1> -> vector<4xf32>
