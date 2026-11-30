import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.bcss_wcsp.multiscale import fullres_followup_validation as run
from experiments.bcss_wcsp.multiscale.fullres_expanded import digest
from wcsp.config import ProblemConfig
from wcsp.evaluate.pixel import pixel_report


def test_runtime_recovers_recorded_sources_and_refuses_to_overwrite_them(tmp_path,monkeypatch):
    from experiments.bcss_wcsp.multiscale import frozen_runtime as runtime
    repo=tmp_path/'repo';repo.mkdir()
    source=repo/'wcsp/example.py';source.parent.mkdir();source.write_text('updated source')
    frozen=b'original source'
    root=repo/'data/fullres_corrections_20261122';root.mkdir(parents=True)
    (root/'protocol.json').write_text(json.dumps(dict(files={'wcsp/example.py':runtime.sha(frozen)})))
    monkeypatch.setattr(runtime,'REPO',repo)
    monkeypatch.setattr(runtime.subprocess,'check_output',lambda *a,**k:frozen)
    destination=tmp_path/'runtime'
    runtime.build(destination)
    assert (destination/'wcsp/example.py').read_bytes()==frozen
    assert source.read_text()=='updated source'
    runtime.build(destination)
    (destination/'wcsp/example.py').write_text('changed runtime')
    with pytest.raises(ValueError,match='Refusing to replace'):
        runtime.build(destination)


def test_selection_preserves_exact_dev_settings_and_sets_validation_only():
    source=json.loads(Path('experiments/bcss_wcsp/results/full512_20261123/provenance.json').read_text())['protocols']['corrections']
    original=copy.deepcopy(source)
    rows=run.selected_treatments(source)
    assert tuple(r['name'] for r in rows)==run.NAMES
    for row in rows:
        old=copy.deepcopy(next(t for t in source['treatments'] if t['name']==row['name']))
        old['config']['dataset']['split']='val'
        assert row==old
    assert source==original


def test_cached_full_resolution_tile_is_audited_and_resumable(tmp_path,monkeypatch):
    source=tmp_path/'inputs';source.mkdir()
    probs=np.full((5,512,512),.025,np.float16);probs[0]=.9
    target=np.zeros((512,512),np.uint8)
    np.savez(source/'0000.npz',id='tile',probs=probs,target=target)
    dev=tmp_path/'dev';dev.mkdir()
    (dev/'presence_prior.json').write_text(json.dumps(dict(cost=[0]*32)))
    root=tmp_path/'run';root.mkdir();(root/'protocol.json').write_text('{}')
    spec=dict(name='hierarchy',levels=1,size=4,mu=0,block_alpha=1,block_lam=1,
              block_types=[1,2],max_rounds=None,block_max_sweeps=None,
              pixel=dict(name='blocks',block=100,max_rounds=None,inner=dict(name='icm',max_sweeps=None)))
    row=dict(name='control',family='temperature',control='control',
             config=dict(problem=ProblemConfig(lam=1).to_dict(),solver=spec))
    record=dict(index=0,id='tile',roi='r',sha256=digest(source/'0000.npz'))
    protocol=dict(dev_root=str(dev),source_root=str(tmp_path),samples=[record],treatments=[row])
    monkeypatch.setattr(run,'verify',lambda _:protocol)
    run.solve(root,0,shards=1)
    path=root/'runs/control/val/samples/0000.json'
    data=json.loads(path.read_text())
    assert data['converged'] and data['audit']['improving_variables']==0
    assert data['icm_sweeps']>0 and data['icm_calls']>0
    stamp=path.stat().st_mtime_ns
    run.solve(root,0,shards=1)
    assert path.stat().st_mtime_ns==stamp
    data['protocol_sha256']='other';path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Invalid existing'):
        run.solve(root,0,shards=1)


def test_report_withholds_partial_metrics_and_rejects_unaudited_tiles(tmp_path,monkeypatch):
    root=tmp_path
    (root/'protocol.json').write_text('{}')
    directory=root/'runs/control/val/samples';directory.mkdir(parents=True)
    cm=np.eye(5,dtype=int)
    protocol=dict(samples=[dict(index=0,id='a',roi='r'),dict(index=1,id='b',roi='r')],
        treatments=[dict(name='control',control='control')],validation_tiles=2,
        ignored_tiles=[],baseline=pixel_report(cm),interpretation='test')
    monkeypatch.setattr(run,'verify',lambda _:protocol)
    record=dict(index=0,id='a',protocol_sha256=digest(root/'protocol.json'),converged=True,
                audit=dict(improving_variables=0))
    path=directory/'0000.json';path.write_text(json.dumps(record))
    np.savez(directory/'0000.npz',id='a',argmax_confusion=cm,wcsp_confusion=cm)
    run.report(root)
    row=json.loads((root/'summary.json').read_text())['results'][0]
    assert row['samples']==1 and row['status']=='Incomplete'
    assert 'metrics' not in row and 'vs_control' not in row
    record['audit']['improving_variables']=1;path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='Invalid audited'):
        run.report(root)
