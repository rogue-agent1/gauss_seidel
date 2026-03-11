#!/usr/bin/env python3
"""Gauss-Seidel iterative solver for Ax=b — zero deps."""

def gauss_seidel(A, b, x0=None, tol=1e-10, max_iter=1000):
    n = len(b)
    x = list(x0) if x0 else [0.0]*n
    for it in range(max_iter):
        x_old = x[:]
        for i in range(n):
            s = sum(A[i][j]*x[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i][i]
        if max(abs(x[i]-x_old[i]) for i in range(n)) < tol:
            return x, it+1
    return x, max_iter

def jacobi(A, b, x0=None, tol=1e-10, max_iter=1000):
    n = len(b)
    x = list(x0) if x0 else [0.0]*n
    for it in range(max_iter):
        x_new = [0.0]*n
        for i in range(n):
            s = sum(A[i][j]*x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i][i]
        if max(abs(x_new[i]-x[i]) for i in range(n)) < tol:
            return x_new, it+1
        x = x_new
    return x, max_iter

def test():
    A = [[4,1,-1],[2,7,1],[1,-3,12]]
    b = [3,19,31]
    x_gs, it_gs = gauss_seidel(A, b)
    x_j, it_j = jacobi(A, b)
    # Verify Ax ≈ b
    for i in range(3):
        res = sum(A[i][j]*x_gs[j] for j in range(3))
        assert abs(res - b[i]) < 1e-6
    print(f"GS: x={[f'{v:.4f}' for v in x_gs]} in {it_gs} iters")
    print(f"Jacobi: x={[f'{v:.4f}' for v in x_j]} in {it_j} iters")
    assert it_gs <= it_j  # GS typically converges faster
    print("All tests passed!")

if __name__ == "__main__": test()
