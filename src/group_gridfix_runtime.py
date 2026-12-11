"""Versioned valid-only geometric deduplication; recognition and Solver unchanged."""
from dataclasses import asdict
from src import group_recognition_runtime as parent,grid_detection_v2 as grid,versioned_json as j

VERSION='recognition-group-ink-ocr-gridfix-v2'
FREEZE=parent.e.ROOT/'metadata/manifests'/f'{VERSION}.json'
SOURCES=['src/grid_detection_v2.py','src/group_gridfix_runtime.py','src/final_recognition_selection.py','src/stage7_final_api.py']
POLICY=dict(parent.POLICY,architecture=VERSION,detector_version=grid.VERSION,detector_config=asdict(grid.GridConfig()))

def freeze_architecture(evidence):
    old=parent.verify_freeze()
    record={'schema_name':'sudoku-recognition-architecture','schema_version':1,'architecture_version':VERSION,
      'approval':'owner authorized only valid-candidate geometric deduplication repair;2026-12-11',
      'policy':POLICY,'models':old['models'],'versions':old['versions'],
      'parent_manifest_sha256':parent.e.digest(parent.FREEZE),
      'sources':{p:parent.e.digest(parent.e.ROOT/p) for p in SOURCES},
      'evidence':{str(evidence.relative_to(parent.e.ROOT)):parent.e.digest(evidence)},
      'change':'Only geometrically valid candidates suppress overlapping candidates; all prior gates/caps unchanged',
      'limits':['no new OCR inference or independent Test','old Group development scores are inherited evidence, not v2 full-pipeline scores',
                'first and third final-smoke display photos still fail geometry','all81cells require user confirmation']}
    return j.write(FREEZE,record)

def verify_freeze():
    previous=parent.verify_freeze();record=j.read(FREEZE)
    if record['policy']!=POLICY or record['parent_manifest_sha256']!=parent.e.digest(parent.FREEZE):raise ValueError('Final policy/parent changed')
    if record['models']!=previous['models'] or record['versions']!=previous['versions']:raise ValueError('Models/dependencies changed')
    for p,h in {**record['sources'],**record['evidence']}.items():
        if parent.e.digest(parent.e.ROOT/p)!=h:raise ValueError('Final pinned file changed:'+p)
    return record

class Pipeline(parent.Pipeline):
    def __init__(self,models=None,verify=True,detector=None,extractor=None):
        self.record=verify_freeze() if verify else {'architecture_version':VERSION,'models':{},'versions':{}}
        self.model_hash=parent.e.digest(FREEZE) if verify else 'test'
        self.models=models;self.detector=detector or grid.detect_grid;self.extractor=extractor or parent.grid.extract_cells
