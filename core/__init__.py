"""Anten Analiz core."""
import warnings

# numpy + Apple Accelerate raise spurious floating-point warnings in matmul
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
