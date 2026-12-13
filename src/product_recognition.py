"""Release adapter around the unchanged v2 OCR and standard detector."""
from pathlib import Path

from src import adaptive_grid_recovery as recovery, group_gridfix_runtime as baseline, versioned_json

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'recognition-group-ink-ocr-gridfix-v2.1'
FREEZE = ROOT / 'metadata/manifests/recognition-group-ink-ocr-gridfix-v2.1.json'


def verify_freeze():
    original = baseline.verify_freeze()
    release = versioned_json.read(FREEZE)
    if (release['parent_manifest_sha256'] != baseline.parent.e.digest(baseline.FREEZE)
            or release['models'] != original['models'] or release['versions'] != original['versions']):
        raise ValueError('Product recognition provenance changed')
    for path, digest in release['sources'].items():
        if baseline.parent.e.digest(ROOT / path) != digest:
            raise ValueError('Product pinned source changed: ' + path)
    return release


class Pipeline(baseline.Pipeline):
    def __init__(self):
        # The worker serializes requests, and each detection/extraction pair shares only small geometry metadata.
        super().__init__(verify=False, detector=self.detect, extractor=self.extract)
        self.record = verify_freeze()
        self.model_hash = baseline.parent.e.digest(FREEZE)
        self.detection = None

    def detect(self, rgb):
        primary = baseline.grid.detect_grid(rgb)
        self.detection = recovery.recover(rgb, primary)
        return self.detection

    def extract(self, rgb, corners):
        if self.detection.get('geometry_path', 'standard') != 'standard':
            return recovery.extract_observed(rgb, self.detection)
        return baseline.parent.grid.extract_cells(rgb, corners)

    def recognize(self, data):
        try:
            result, assets = super().recognize(data)
            detection = result['detection']
            detection.setdefault('geometry_path', 'standard')
            if result.get('extraction'):
                result['extraction']['geometry_path'] = detection['geometry_path']
            return result, assets
        finally:
            self.detection = None
