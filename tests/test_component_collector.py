"""Executable fixed-protocol revalidation contracts; no tensor runtime imports."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT/'tools/protocol'


@pytest.fixture
def collector(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec=importlib.util.spec_from_file_location('fixed_collector',SCRIPTS/'collect_component_scorecard.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def packets(collector):
    spec=next(iter(collector.SPECS.values()))
    return [dict(interpreter={'pid':i+1},jittor_commit='c'*40,integration_commit='a'*40,
        measurement_source_sha256={'framework/@commit':'c'*40,'@commit':'a'*40})
        for i in range(6 if spec['level']==3 else 4)]


@pytest.mark.parametrize('fault',['missing-phase','reused-worker','wrong-core','wrong-integration'])
def test_revalidation_rejects_incomplete_or_misattributed_phases(collector,fault):
    values=packets(collector);spec=next(iter(collector.SPECS.values()))
    collector.validate_phase_packets(values,spec)
    if fault=='missing-phase':values.pop()
    elif fault=='reused-worker':values[-1]['interpreter']['pid']=values[0]['interpreter']['pid']
    elif fault=='wrong-core':values[-1]['jittor_commit']='f'*40
    else:values[-1]['integration_commit']='f'*40
    with pytest.raises(ValueError):collector.validate_phase_packets(values,spec)


def test_gate_identity_names_the_real_launcher_and_registered_case(collector):
    for repo,spec in collector.SPECS.items():
        gate=collector.gate_identity(repo,'cpu')
        assert (ROOT/gate['entrypoint']).is_file()
        cases=__import__('_ecosystem_cases').CASES
        assert gate['case']==spec['case'] and gate['case'] in cases
        assert gate['device']=='cpu'


def test_collector_main_revalidates_before_writing_and_refuses_duplicate_inputs(collector,tmp_path,monkeypatch):
    import _component_installation as installation
    repo=next(iter(collector.SPECS));run=tmp_path/'measurements';run.mkdir()
    (run/'verify-report.json').write_text(json.dumps({'device':'cpu'}))
    frozen={'framework/@commit':'c'*40,'@commit':'a'*40}
    calls=[]
    monkeypatch.setattr(installation,'framework_snapshot',lambda *a,**k:copy.deepcopy(frozen))
    monkeypatch.setattr(installation,'source_descriptor',lambda *a: {'repo':repo,'synthetic_host_fixture':True})
    def collect(*args):
        calls.append(args)
        return {'synthetic_host_fixture':True,'evidence':{'gate':collector.gate_identity(repo,'cpu')}}
    monkeypatch.setattr(collector,'collect',collect)
    output=tmp_path/'accepted.json'
    argv=['--jittor-source',str(tmp_path/'core'),'--upstream',repo+'='+str(tmp_path/'upstream'),
          '--wheel',repo+'='+str(tmp_path/'wheel.whl'),'--run',repo+'='+str(run),
          '--platform','cpu='+str(tmp_path/'platform.json'),'--baseline','a'*40,
          '--report','docs/testing.md','--command','synthetic host fixture','--output',str(output)]
    assert collector.main(argv)==0 and len(calls)==1
    result=json.loads(output.read_text())
    assert result['integration_commit']=='a'*40 and result['jittor_commit']=='c'*40
    assert result['schema_version']==2
    assert result['accepted'][0]['evidence']['gate']==collector.gate_identity(repo,'cpu')
    with pytest.raises(ValueError,match='new output'):collector.main(argv)
    output.unlink()
    with pytest.raises(ValueError,match='duplicate'):collector.main(argv+['--run',repo+'='+str(run)])
    assert not output.exists()
    monkeypatch.setattr(collector,'collect',lambda *a: (_ for _ in ()).throw(ValueError('corrupt raw phase')))
    with pytest.raises(ValueError,match='corrupt raw phase'):collector.main(argv)
    assert not output.exists()


@pytest.mark.parametrize('repo, expected', [('unknown', 'fixed component'), ('torchmetrics', 'Missing explicit Jittor source')])
def test_cli_enters_source_validation_without_missing_main_repository_modules(tmp_path,repo,expected):
    result=subprocess.run([sys.executable,'-S',str(SCRIPTS/'collect_component_scorecard.py'),
        '--jittor-source',str(tmp_path/'missing-core'),'--upstream',repo+'=/tmp',
        '--wheel',repo+'=/tmp/wheel','--run',repo+'=/tmp/run','--platform','cpu=/tmp/platform',
        '--baseline','a'*40,'--report','docs/testing.md','--command','fixture',
        '--output',str(tmp_path/'output.json')],capture_output=True,text=True,cwd=tmp_path)
    assert result.returncode!=0
    assert expected in result.stderr
    assert 'ModuleNotFoundError' not in result.stderr
    assert not (tmp_path/'output.json').exists()
