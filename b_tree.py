#!/usr/bin/env python3
"""
Binary Tree Systolic Array for Matrix-Vector Multiplication
Pure Python implementation without third-party libraries

This implementation uses a binary tree architecture to compute V = A*U,
where A is an m×n matrix and U is a vector of length n.

Architecture:
- Binary tree with n leaf processors (assume n = 2^k)
- Each leaf processor stores one element of vector U
- Matrix A is fed row by row into the leaf processors
- Leaf processors compute: result = a[i][k] * u[k]
- Internal nodes are adders that sum their two children
- Root outputs the final dot product

I built the Algorithm based on these resources:
Leighton, F. T. (1992). Introduction to Parallel Algorithms and Architectures:
Arrays • Trees • Hypercubes. Morgan Kaufmann Publishers.
Lecture Notes and SLides.

And:
Kung, H. T., & Leiserson, C. E. (1979). Systolic arrays (for VLSI).
Sparse Matrix Proceedings, 256-282.
- Section on tree-structured systolic arrays

"""

import sys
import math


def generate_matrix(rows, cols, seed=42):
    """Generate a matrix with pseudo-random values for demonstration."""
    matrix = []
    val = seed
    for i in range(rows):
        row = []
        for j in range(cols):
            val = (val * 1103515245 + 12345) % (2**31)
            row.append((val % 9) + 1)
        matrix.append(row)
    return matrix


def generate_vector(length, seed=17):
    """Generate a vector with pseudo-random values for demonstration."""
    vector = []
    val = seed
    for i in range(length):
        val = (val * 1103515245 + 12345) % (2**31)
        vector.append((val % 9) + 1)
    return vector


def print_matrix(matrix, name="Matrix"):
    """print a matrix."""
    print(f"\n{name}:")
    for row in matrix:
        print("  " + " ".join(f"{val:4d}" for val in row))


def print_vector(vector, name="Vector"):
    """ print a vector."""
    print(f"\n{name}:")
    print("  [" + ", ".join(f"{val:4d}" for val in vector) + "]")


def next_power_of_2(n):
    """Find the next power of 2 >= n."""
    if n <= 0:
        return 1
    power = 1
    while power < n:
        power *= 2
    return power


class TreeNode:
    """Represents a node in the binary tree."""

    def __init__(self, node_id, is_leaf=False, u_value=None):
        self.node_id = node_id
        self.is_leaf = is_leaf
        self.u_value = u_value  # Only for leaf nodes
        self.value = 0  # Current computed value
        self.left = None
        self.right = None
        self.parent = None


def build_tree(n, u_vector):
    """
    Build a complete binary tree with n leaf nodes.
    n should be a power of 2 for a complete binary tree.
    """
    # Pad vector if needed
    tree_size = next_power_of_2(n)
    u_padded = u_vector + [0] * (tree_size - n)

    # Create leaf nodes
    leaves = []
    for i in range(tree_size):
        leaf = TreeNode(f"L{i}", is_leaf=True, u_value=u_padded[i])
        leaves.append(leaf)

    # Build tree bottom-up
    current_level = leaves
    node_counter = 0

    while len(current_level) > 1:
        next_level = []
        for i in range(0, len(current_level), 2):
            parent = TreeNode(f"N{node_counter}")
            parent.left = current_level[i]
            parent.right = current_level[i + 1]
            current_level[i].parent = parent
            current_level[i + 1].parent = parent
            next_level.append(parent)
            node_counter += 1
        current_level = next_level

    root = current_level[0]
    return root, leaves, tree_size


def get_tree_height(n):
    """Calculate tree height for n leaf nodes (power of 2)."""
    tree_size = next_power_of_2(n)
    return int(math.log2(tree_size))


def collect_all_nodes(root):
    """Collect all nodes in the tree (BFS order)."""
    if root is None:
        return []

    nodes = []
    queue = [root]

    while queue:
        node = queue.pop(0)
        nodes.append(node)
        if node.left:
            queue.append(node.left)
        if node.right:
            queue.append(node.right)

    return nodes


def tree_matmul(A, u, verbose=True):
    """
    Perform matrix-vector multiplication using binary tree systolic array.

    Args:
        A: m×n matrix (list of lists)
        u: vector of length n (list)
        verbose: whether to print step-by-step execution

    Returns:
        Result vector v of length m
    """
    m = len(A)  # number of rows
    n = len(A[0]) if m > 0 else 0  # number of columns

    if len(u) != n:
        raise ValueError(
            f"Vector length {len(u)} doesn't match matrix columns {n}")

    # Build binary tree
    root, leaves, tree_size = build_tree(n, u)
    tree_height = get_tree_height(n)

    # Result vector
    v = []

    if verbose:
        print("\n" + "="*80)
        print("BINARY TREE SYSTOLIC ARRAY - Matrix-Vector Multiplication")
        print("="*80)
        print(f"\nMatrix dimensions: {m}×{n}")
        print(f"Tree structure:")
        print(f"  - Leaf nodes: {tree_size} (padded from {n})")
        print(f"  - Tree height: {tree_height}")
        print(f"  - Total processors: {2 * tree_size - 1}")
        print(f"  - First result after: {tree_height} steps")
        print(f"  - Total computation time: {tree_height + m - 1} steps")

    # Process each row of matrix A
    for row_idx in range(m):
        if verbose:
            print("\n" + "="*80)
            print(f"PROCESSING ROW {row_idx} of Matrix A")
            print("="*80)
            print(f"Row {row_idx}: {A[row_idx]}")

        # Pad row if needed
        a_row = A[row_idx] + [0] * (tree_size - n)

        # Reset all node values
        all_nodes = collect_all_nodes(root)
        for node in all_nodes:
            node.value = 0

        # Simulate computation through the tree
        # Step 1: Leaves compute multiplication
        if verbose:
            print(f"\n--- Step 1: Leaf Computation ---")

        for i, leaf in enumerate(leaves):
            leaf.value = a_row[i] * leaf.u_value
            if verbose and i < n:  # Only show non-padded leaves
                print(
                    f"  Leaf L{i}: {a_row[i]} * {leaf.u_value} = {leaf.value}")

        # Steps 2 to tree_height: Propagate up the tree
        for level in range(1, tree_height + 1):
            if verbose:
                print(
                    f"\n--- Step {level + 1}: Level {level} (from bottom) ---")

            # Process nodes at this level
            nodes_at_level = []
            queue = [(root, 0)]
            while queue:
                node, depth = queue.pop(0)
                if depth == tree_height - level:
                    nodes_at_level.append(node)
                if node.left:
                    queue.append((node.left, depth + 1))
                if node.right:
                    queue.append((node.right, depth + 1))

            for node in nodes_at_level:
                if node.left and node.right:
                    left_val = node.left.value
                    right_val = node.right.value
                    node.value = left_val + right_val
                    if verbose:
                        print(
                            f"  Node {node.node_id}: {left_val} + {right_val} = {node.value}")

        # Root now contains the result
        result = root.value
        v.append(result)

        if verbose:
            print(f"\n✓ Row {row_idx} complete! V[{row_idx}] = {result}")

    return v


def standard_matvec_multiply(A, u):
    """Standard matrix-vector multiplication for verification."""
    m = len(A)
    n = len(A[0]) if m > 0 else 0
    v = [0] * m

    for i in range(m):
        for j in range(n):
            v[i] += A[i][j] * u[j]

    return v


def main():
    # Parse command line arguments
    if len(sys.argv) > 2:
        m = int(sys.argv[1])  # rows
        n = int(sys.argv[2])  # columns
    else:
        m, n = 4, 4  # default size

    print("\n" + "="*80)
    print("BINARY TREE SYSTOLIC ARRAY FOR MATRIX-VECTOR MULTIPLICATION")
    print("Pure Python Implementation")
    print("="*80)

    # Generate test data
    A = generate_matrix(m, n)
    u = generate_vector(n)

    print_matrix(A, f"Matrix A ({m}×{n})")
    print_vector(u, f"Vector u (length {n})")

    # Perform tree-based multiplication with visualization
    v_tree = tree_matmul(A, u, verbose=True)

    # Verify with standard multiplication
    v_standard = standard_matvec_multiply(A, u)

    # Display results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print_vector(v_tree, "Result from Binary Tree")
    print_vector(
        v_standard, "Result from Standard Multiplication (verification)")

    # Verify correctness
    if v_tree == v_standard:
        print("\n✓ Results match! Binary tree implementation is correct.")
    else:
        print("\n✗ Results don't match! There may be an error.")

    # Complexity analysis
    tree_size = next_power_of_2(n)
    tree_height = int(math.log2(tree_size))
    total_processors = 2 * tree_size - 1

    print("\n" + "="*80)
    print("COMPLEXITY ANALYSIS")
    print("="*80)
    print(f"Time complexity: T(n) = O(log n + m)")
    print(f"  - Tree height (log n): {tree_height}")
    print(f"  - First result appears after: {tree_height} steps")
    print(f"  - Processing remaining rows: {m - 1} steps")
    print(
        f"  - Total time: {tree_height} + {m - 1} = {tree_height + m - 1} steps")
    print(f"  - For m ≅ n: T(n) = O(n)")
    print(f"\nNumber of processors: {total_processors}")
    print(f"  - Leaf processors: {tree_size}")
    print(f"  - Internal processors: {tree_size - 1}")
    print(f"  - Total: 2n - 1 = O(n)")
    print(f"\nCost (processors × time): C(n) = O(n²)")
    print(f"  - Processors: {total_processors} = O(n)")
    print(f"  - Time: {tree_height + m - 1} = O(n)")
    print(f"  - Cost: O(n) × O(n) = O(n²)")
    print(f"\nSequential time: T_seq = O(mn) = O(n²) when m ≅ n")
    print(f"  - Algorithm is cost-optimal since C(n) = T_seq")


if __name__ == "__main__":
    main()
