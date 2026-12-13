"""Final bounded grid repair; previous frozen startup modules remain unchanged."""
import os

def runtime_module():
    choice=os.environ.get('SUDOKU_RECOGNITION_ARCHITECTURE','group').strip()
    if choice=='group':
        from src import group_gridfix_runtime as runtime
    elif choice=='group-v1':
        from src import group_recognition_runtime as runtime
    elif choice=='baseline':
        from src import recognition_runtime as runtime
    else:raise ValueError('Architecture selector must be group, group-v1 or baseline')
    return runtime

def pipeline():
    runtime = runtime_module()
    if runtime.VERSION == 'recognition-group-ink-ocr-gridfix-v2':
        from src.product_recognition import Pipeline
        return Pipeline()
    return runtime.Pipeline()
