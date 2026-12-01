from csv import DictReader
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root=Path.cwd()
work=root/'work'
output=root/'outputs'
runs={'6-view-stress-and-physical':('controlled-pilot',24),'12-view-physical':('nested-pilot',4),'6-view-recoverable-exposure':('recoverable-pilot',4)}
checks={}
for key,(name,count) in runs.items():
    run=work/name
    manifest=json.loads((run/'run.json').read_text())
    evaluations=sorted(run.glob('scan*/*/*/evaluation/metrics.json'))
    assert len(evaluations)==count,(key,len(evaluations))
    with (run/'reconstruction.csv').open() as stream: assert len(list(DictReader(stream)))==count*3
    for scene in run.glob('scan*'):
        meta=[json.loads(x.read_text()) for x in scene.glob('*/manifest.json')]
        assert len({x['camera_hash'] for x in meta})==1
        assert len({x['fixed_reference_sha256'] for x in meta})==1
        assert len({x['initialization_xyz_sha256'] for x in meta})==1
        for case in meta:
            assert not set(case['training_views']) & set(case['heldout_views'])
            if key.endswith('recoverable-exposure'):
                assert all(x['clipping_fraction']==0 for x in case['degradation'].values())
        initializations=set()
        for f in scene.glob('*/*/evaluation/metrics.json'):
            model=json.loads(f.read_text()); initializations.add(model['exported_initialization_sha256'])
            ply=Path(model['checkpoint']); assert ply.is_file()
            assert hashlib.sha256(ply.read_bytes()).hexdigest()==model['checkpoint_sha256']
            input_dir=Path(model['command'][3])
            assert {int(p.stem) for p in (input_dir/'images').glob('*.png')}==set(meta[0]['training_views'])
        assert len(initializations)==1
    checks[key]={'reconstructions':count,'view_rows':count*3,'shared_initialization_and_reference_checked':True,'checkpoint_hashes_checked':True,'export_has_only_training_images':True}
first=json.loads((work/'controlled-pilot/scan1/E3/manifest.json').read_text())
more=json.loads((work/'nested-pilot/scan1/E3/manifest.json').read_text())
for k in ['initialization_xyz_sha256','fixed_reference_sha256']:
    assert first[k]==more[k],(k,first[k],more[k])
assert set(first['training_views']) < set(more['training_views'])
checks['nested_controls']={'initialization_and_evaluation_reference_sha256_identical':True,'training_views_nested':True}
(work/'evidence_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
files={}
for key,(name,_) in runs.items():
    directory=work/name
    for f in directory.rglob('*'):
        if f.is_file(): files[f'{key}/{f.relative_to(directory).as_posix()}']=f
for name,prefix in [('executed-source-6','exact-6-view-source'),('gpu-validation','gpu-validation'),('lpips-all','lpips')]:
    folder=work/name
    for f in folder.rglob('*'):
        if f.is_file(): files[f'{prefix}/{f.relative_to(folder).as_posix()}']=f
for name in ['romav2.json','romatch.json']:
    files[f'matcher-comparison/{name}']=work/'matcher-comparison'/name
for name in ['reference-comparison.json','natural-attribution.json','evidence_validation.json']:
    files[f'validation/{name}']=work/name
with ZipFile(output/'DTU_pilot_evidence.zip','w',compression=ZIP_DEFLATED,compresslevel=2) as archive:
    for key,path in sorted(files.items()): archive.write(path,key)
with ZipFile(output/'DTU_pilot_evidence.zip') as archive:
    assert archive.testzip() is None
    assert len(archive.namelist())==len(files)
print(json.dumps(checks,indent=2)); print('archive files',len(files)); print('archive bytes',(output/'DTU_pilot_evidence.zip').stat().st_size)
