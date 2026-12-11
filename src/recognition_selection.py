"""Explicit startup selection; no silent fallback between scientific versions."""
import os

def runtime_module():
    choice=os.environ.get('SUDOKU_RECOGNITION_ARCHITECTURE','group').strip()
    if choice=='group':
        from src import group_recognition_runtime as runtime
    elif choice=='baseline':
        from src import recognition_runtime as runtime
    else:raise ValueError('SUDOKU_RECOGNITION_ARCHITECTURE must be group or baseline')
    return runtime

def pipeline():return runtime_module().Pipeline()
