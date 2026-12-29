///|
/// Deterministic comparator for MST edges: weight ascending, then canonical endpoint indices.
fn compare_mst_edges(a : MstEdge, b : MstEdge) -> Int32 {
  if a.weight < b.weight {
    -1
  } else if a.weight > b.weight {
    1
  } else {
    let a_lo = if a.u <= a.v { a.u } else { a.v }
    let a_hi = if a.u <= a.v { a.v } else { a.u }
    let b_lo = if b.u <= b.v { b.u } else { b.v }
    let b_hi = if b.u <= b.v { b.v } else { b.u }
    if a_lo < b_lo {
      -1
    } else if a_lo > b_lo {
      1
    } else if a_hi < b_hi {
      -1
    } else if a_hi > b_hi {
      1
    } else {
      0
    }
  }
}

///|
/// Iterative path-halving Union-Find lookup over single-linkage cluster IDs.
fn uf_find(parents : Array[Int32], start : Int32) -> Int32 {
  let mut root = start
  while parents[root] != root {
    root = parents[root]
  }
  let mut cur = start
  while parents[cur] != root {
    let next = parents[cur]
    parents[cur] = root
    cur = next
  }
  root
}

///|
/// Builds the (N - 1)-step single-linkage dendrogram from MST edges.
fn build_single_linkage(
  n : Int32,
  mst_edges : Array[MstEdge],
) -> Array[LinkageStep] {
  if n <= 1 {
    return []
  }
  let sorted = mst_edges.copy()
  sorted.sort_by(compare_mst_edges)

  let total_nodes = 2 * n - 1
  let uf_parent = Array::make(total_nodes, 0)
  let node_size = Array::make(total_nodes, 1)
  for i = 0; i < total_nodes; i = i + 1 {
    uf_parent[i] = i
  }

  let steps : Array[LinkageStep] = Array(capacity=n - 1)
  for s = 0; s < n - 1; s = s + 1 {
    let edge = sorted[s]
    let ru = uf_find(uf_parent, edge.u)
    let rv = uf_find(uf_parent, edge.v)
    let left = if ru <= rv { ru } else { rv }
    let right = if ru <= rv { rv } else { ru }
    let new_node = n + s
    let new_size = node_size[left] + node_size[right]
    uf_parent[left] = new_node
    uf_parent[right] = new_node
    uf_parent[new_node] = new_node
    node_size[new_node] = new_size
    steps.push({ left, right, distance: edge.weight, size: new_size, })
  }
  steps
}
