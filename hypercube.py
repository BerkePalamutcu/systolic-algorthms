#!/usr/bin/env python3
"""
Hypercube Architecture Matrix-Matrix Multiplication
Pure Python implementation without third-party libraries

This implementation simulates a hypercube (binary n-cube) architecture for computing C = A*B,
where A is an m×n matrix, B is an n×p matrix, and C is an m×p matrix.

Architecture:
- 3D hypercube structure: processors P(d,i,j) where d=0, i=0..m-1, j=0..p-1
- Initially, A and B values are in processors P(0,i,j) with hardcoded i and j
- Broadcast operations distribute A rows and B columns through the hypercube
- Each processor P(0,i,j) computes element C[i][j]

Algorithm based on:
Leighton, F. T. (1992). Introduction to Parallel Algorithms and Architectures:
Arrays • Trees • Hypercubes. Morgan Kaufmann Publishers.

And other resources:
Quinn, M. J. (1994). Parallel Computing: Theory and Practice (2nd ed.).
McGraw-Hill.
"""

import sys


def generate_matrix(rows, cols, seed=42):
    """Generate a matrix with pseudo-random values for demonstration."""
    matrix = []
    val = seed
    for i in range(rows):
        row = []
        for j in range(cols):
            # Simple pseudo-random generation
            val = (val * 1103515245 + 12345) % (2**31)
            row.append((val % 9) + 1)  # Values between 1 and 9
        matrix.append(row)
    return matrix


def print_matrix(matrix, name="Matrix"):
    """Pretty print a matrix."""
    print(f"\n{name}:")
    for row in matrix:
        print("  " + " ".join(f"{val:4d}" for val in row))


def hypercube_matmul(A, B, verbose=True):
    """
    Perform matrix-matrix multiplication using hypercube architecture simulation.

    Args:
        A: m×n matrix (list of lists)
        B: n×p matrix (list of lists)
        verbose: whether to print step-by-step execution

    Returns:
        Result matrix C (m×p)

    Algorithm:
        - 3D hypercube: processors P(d,i,j) where d=0, i=0..m-1, j=0..p-1
        - Initially: A rows stored in P(0,i,0), B columns stored in P(0,0,j)
        - Broadcast phase:
            * Broadcast row i of A to all processors P(0,i,*)
            * Broadcast column j of B to all processors P(0,*,j)
        - Computation phase:
            * Each processor P(0,i,j) computes C[i][j] = sum of A[i][k]*B[k][j]
        - Hypercube dimension: log2(max(m,p)) for broadcasting
    """
    m = len(A)  # rows of A
    n = len(A[0]) if m > 0 else 0  # cols of A / rows of B

    if len(B) != n:
        raise ValueError(
            f"Matrix dimensions incompatible: A is {m}×{n}, B is {len(B)}×?")

    p = len(B[0]) if n > 0 else 0  # cols of B

    # Initialize result matrix
    C = [[0 for _ in range(p)] for _ in range(m)]

    if verbose:
        print("\n" + "="*80)
        print("HYPERCUBE ARCHITECTURE SIMULATION - Matrix-Matrix Multiplication")
        print("="*80)
        print(
            f"\nMatrix dimensions: A is {m}×{n}, B is {n}×{p}, C will be {m}×{p}")
        print(f"Hypercube structure: Processors P(0,i,j) where i=0..{m-1}, j=0..{p-1}")
        print(f"Total processors: {m}×{p} = {m*p} processors")

    # Hypercube processor state
    # processors[i][j] stores the state of processor P(0,i,j)
    # Each processor stores: {'A_row': row of A, 'B_col': column of B, 'C': partial result}
    processors = [[{'A_row': None, 'B_col': None, 'C': 0} for _ in range(p)]
                  for _ in range(m)]

    # PHASE 1: INITIAL DISTRIBUTION
    # Following the suggestion: initial values in P(0,i,j) with hardcoded positions
    # Row i of A initially in P(0,i,0)
    # Column j of B initially in P(0,0,j)
    
    if verbose:
        print("\n" + "-"*80)
        print("PHASE 1: INITIAL DISTRIBUTION")
        print("-"*80)
        print("Placing initial values in processors:")
        print("  - Row i of A placed in P(0,i,0)")
        print("  - Column j of B placed in P(0,0,j)")

    # Place row i of A in P(0,i,0)
    for i in range(m):
        processors[i][0]['A_row'] = A[i][:]
        if verbose:
            print(f"  P(0,{i},0): Received row {i} of A: {A[i]}")

    # Place column j of B in P(0,0,j)
    for j in range(p):
        processors[0][j]['B_col'] = [B[k][j] for k in range(n)]
        if verbose:
            print(f"  P(0,0,{j}): Received column {j} of B: {[B[k][j] for k in range(n)]}")

    # PHASE 2: BROADCAST OPERATIONS
    # For a hypercube, broadcasting along dimension d takes log2(size) steps
    # Broadcast row i of A from P(0,i,0) to all P(0,i,*)
    # Broadcast column j of B from P(0,0,j) to all P(0,*,j)
    
    if verbose:
        print("\n" + "-"*80)
        print("PHASE 2: BROADCAST OPERATIONS")
        print("-"*80)

    # Broadcast rows of A: from P(0,i,0) to all P(0,i,*)
    # Using hypercube broadcast: along j dimension
    max_j_dim = p.bit_length() - 1 if p > 0 else 0  # log2(p) for hypercube dimension
    
    for step in range(max_j_dim + 1):
        if verbose:
            print(f"\n--- Broadcast Step {step + 1} (A rows along j dimension) ---")
        
        # Hypercube broadcast: processors at distance 2^step receive data
        for i in range(m):
            for j in range(p):
                if processors[i][j]['A_row'] is None:
                    # Check neighbors in hypercube
                    neighbor_j = j ^ (1 << step)  # Hypercube neighbor at distance 2^step
                    if neighbor_j < p and processors[i][neighbor_j]['A_row'] is not None:
                        processors[i][j]['A_row'] = processors[i][neighbor_j]['A_row'][:]
                        if verbose:
                            print(
                                f"  P(0,{i},{j}): Received A row from P(0,{i},{neighbor_j})")

    # Broadcast columns of B: from P(0,0,j) to all P(0,*,j)
    # Using hypercube broadcast: along i dimension
    max_i_dim = m.bit_length() - 1 if m > 0 else 0  # log2(m) for hypercube dimension
    
    for step in range(max_i_dim + 1):
        if verbose:
            print(f"\n--- Broadcast Step {step + 1} (B columns along i dimension) ---")
        
        # Hypercube broadcast: processors at distance 2^step receive data
        for j in range(p):
            for i in range(m):
                if processors[i][j]['B_col'] is None:
                    # Check neighbors in hypercube
                    neighbor_i = i ^ (1 << step)  # Hypercube neighbor at distance 2^step
                    if neighbor_i < m and processors[neighbor_i][j]['B_col'] is not None:
                        processors[i][j]['B_col'] = processors[neighbor_i][j]['B_col'][:]
                        if verbose:
                            print(
                                f"  P(0,{i},{j}): Received B column from P(0,{neighbor_i},{j})")

    # Verification: All processors should have their data
    if verbose:
        print("\n--- Broadcast Complete ---")
        all_ready = True
        for i in range(m):
            for j in range(p):
                if processors[i][j]['A_row'] is None or processors[i][j]['B_col'] is None:
                    all_ready = False
                    print(f"  WARNING: P(0,{i},{j}) missing data")
        if all_ready:
            print("  All processors have received their data")

    # PHASE 3: COMPUTATION
    # Each processor computes C[i][j]
    if verbose:
        print("\n" + "-"*80)
        print("PHASE 3: COMPUTATION")
        print("-"*80)
        print("Each processor P(0,i,j) computes C[i][j] = sum of A[i][k] * B[k][j]")

    for i in range(m):
        for j in range(p):
            A_row = processors[i][j]['A_row']
            B_col = processors[i][j]['B_col']
            
            if A_row is None or B_col is None:
                raise ValueError(f"Processor P(0,{i},{j}) missing data for computation")

            # Compute C[i][j] = sum over k of A[i][k] * B[k][j]
            result = 0
            for k in range(n):
                result += A_row[k] * B_col[k]
                if verbose:
                    print(
                        f"  P(0,{i},{j}): C[{i}][{j}] += A[{i}][{k}] * B[{k}][{j}] = "
                        f"{A_row[k]} * {B_col[k]} = {A_row[k] * B_col[k]}")

            processors[i][j]['C'] = result
            C[i][j] = result

            if verbose:
                print(f"  P(0,{i},{j}): Final C[{i}][{j}] = {result}")

    if verbose:
        print("\n✓ All computations complete!")

    return C


def standard_matmul(A, B):
    """Standard matrix-matrix multiplication for verification."""
    m = len(A)
    n = len(A[0]) if m > 0 else 0
    p = len(B[0]) if len(B) > 0 else 0

    C = [[0 for _ in range(p)] for _ in range(m)]

    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]

    return C


def matrices_equal(M1, M2):
    """Check if two matrices are equal."""
    if len(M1) != len(M2):
        return False
    for i in range(len(M1)):
        if len(M1[i]) != len(M2[i]):
            return False
        for j in range(len(M1[i])):
            if M1[i][j] != M2[i][j]:
                return False
    return True


def main():
    # Parse command line arguments
    if len(sys.argv) > 3:
        m = int(sys.argv[1])  # rows of A
        n = int(sys.argv[2])  # cols of A / rows of B
        p = int(sys.argv[3])  # cols of B
    else:
        m, n, p = 3, 3, 3  # default size

    print("\n" + "="*80)
    print("HYPERCUBE ARCHITECTURE MATRIX-MATRIX MULTIPLICATION")
    print("Pure Python Implementation")
    print("="*80)

    # Generate test matrices
    A = generate_matrix(m, n, seed=42)
    B = generate_matrix(n, p, seed=17)

    print_matrix(A, f"Matrix A ({m}×{n})")
    print_matrix(B, f"Matrix B ({n}×{p})")

    # Perform hypercube multiplication with visualization
    C_hypercube = hypercube_matmul(A, B, verbose=True)

    # Verify with standard multiplication
    C_standard = standard_matmul(A, B)

    # Display results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print_matrix(C_hypercube, f"Result from Hypercube Architecture C ({m}×{p})")
    print_matrix(
        C_standard, f"Result from Standard Multiplication (verification)")

    # Verify correctness
    if matrices_equal(C_hypercube, C_standard):
        print("\n✓ Results match! Hypercube architecture implementation is correct.")
    else:
        print("\n✗ Results don't match! There may be an error.")
        print("\nDifferences found:")
        for i in range(m):
            for j in range(p):
                if C_hypercube[i][j] != C_standard[i][j]:
                    print(f"  C[{i}][{j}]: hypercube={C_hypercube[i][j]}, "
                          f"standard={C_standard[i][j]}")

    # Complexity analysis
    print("\n" + "="*80)
    print("COMPLEXITY ANALYSIS")
    print("="*80)
    print(f"Time complexity: T(n) = O(n) for n×n matrices")
    print(f"  - Broadcast phase: O(log m) + O(log p) = O(log n) steps")
    print(f"  - Computation phase: O(n) operations per processor")
    print(f"  - Total time: O(log n) + O(n) = O(n)")
    print(f"\nNumber of processors: {m}×{p} = {m*p} processors")
    print(f"  - Hypercube structure with O(n²) processors")
    print(f"\nCost (processors × time): C(n) = O(n³)")
    print(f"  - Number of processors: {m}×{p} = O(n²)")
    print(f"  - Time steps: O(n)")
    print(f"  - Cost: O(n²) × O(n) = O(n³)")
    print(f"\nSequential time: T_seq = O(n³)")
    print(f"  - Algorithm is cost-optimal since C(n) = T_seq")
    print(f"\nSpeedup: S(n) = T_seq / T_parallel = O(n³) / O(n) = O(n²)")
    print(f"  - Achieves quadratic speedup with O(n²) processors")

    print("\n" + "="*80)
    print("ALGORITHM DESCRIPTION")
    print("="*80)
    print("""
Hypercube Architecture Matrix Multiplication:

1. Architecture:
   - 3D hypercube: processors P(d,i,j) where d=0, i=0..m-1, j=0..p-1
   - Each processor P(0,i,j) computes element C[i][j] of the result matrix
   - Hypercube topology: each processor connects to log2(size) neighbors

2. Initial Distribution:
   - Row i of A initially placed in processor P(0,i,0)
   - Column j of B initially placed in processor P(0,0,j)
   - Following hardcoded initial positions as suggested

3. Broadcast Phase:
   - Broadcast row i of A from P(0,i,0) to all processors P(0,i,*)
     * Uses hypercube broadcast along j dimension (log2(p) steps)
   - Broadcast column j of B from P(0,0,j) to all processors P(0,*,j)
     * Uses hypercube broadcast along i dimension (log2(m) steps)
   - Hypercube neighbor: processor at distance 2^d along dimension d

4. Computation Phase:
   - Each processor P(0,i,j) has:
     * Row i of A (all elements A[i][0..n-1])
     * Column j of B (all elements B[0..n-1][j])
   - Computes: C[i][j] = sum over k of A[i][k] * B[k][j]
   - All processors work in parallel

5. Advantages:
   - Efficient broadcast: O(log n) steps instead of O(n)
   - Parallel computation: all processors work simultaneously
   - Hypercube topology provides high connectivity
    """)


if __name__ == "__main__":
    main()
