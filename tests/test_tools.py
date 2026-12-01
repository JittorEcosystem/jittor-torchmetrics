"""Negative gates for source integrity, evidence and synchronized measurement."""
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import _measure
import _runtime
import benchmark_cuda
import upstream_inventory
import run_upstream_tests
import support_matrix


def test_snapshot_and_catalog_are_current():
    lock,catalog=upstream_inventory.check()
    assert lock['files'] and catalog['entries']
    for nodes in json.loads((ROOT/'support/upstream-suites.json').read_text())['suites'].values():
        run_upstream_tests.select_nodes(lock,'smoke',nodes)


def test_changed_official_bytes_are_rejected(tmp_path,monkeypatch):
    upstream=tmp_path/'upstream';snapshot=upstream/'fake';snapshot.mkdir(parents=True)
    (snapshot/'test.py').write_text('modified')
    (upstream/'lock.json').write_text(json.dumps({'snapshot':'fake','files':{'test.py':hashlib.sha256(b'original').hexdigest()}}))
    monkeypatch.setattr(upstream_inventory,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='snapshot bytes'):
        upstream_inventory.check()


def test_static_registry_discovery_does_not_execute_upstream(tmp_path):
    source='from nowhere import OrderedDict\nCONFIG_MAPPING_NAMES = OrderedDict([("alpha", "AlphaConfig"), ("beta", "BetaConfig")])\nraise RuntimeError("never execute")\n'
    path=tmp_path/'src/mapping.py';path.parent.mkdir();path.write_text(source)
    catalog=upstream_inventory.derive(tmp_path,{'repository':'https://example.invalid/lib','commit':'a'*40,'files':{'src/mapping.py':'unused'}})
    assert {row['name'] for row in catalog['entries']}=={'alpha','beta'}


def test_backend_identity_rejects_native_oracle_as_candidate():
    class Var:pass
    class Tensor:pass
    native=SimpleNamespace(Tensor=Tensor)
    candidate=SimpleNamespace(Tensor=type('Candidate',(Var,),{}))
    jt=SimpleNamespace(Var=Var)
    with pytest.raises(RuntimeError):_runtime.require_identity(native,'jittor',jt)
    with pytest.raises(RuntimeError):_runtime.require_identity(candidate,'torch',jt)
    _runtime.require_identity(candidate,'jittor',jt)
    _runtime.require_identity(native,'torch',None)


def test_jittor_cpu_measurement_flushes_lazy_work(monkeypatch):
    events=[]
    class Var:pass
    jt=SimpleNamespace(Var=Var,sync_all=lambda:events.append('flush'))
    monkeypatch.setitem(sys.modules,'jittor',jt)
    _runtime.synchronize(SimpleNamespace(Tensor=Var),'cpu')
    assert events==['flush']


def test_measurement_counts_warmup_and_waits_after_each_step(monkeypatch):
    events=[];clock=iter([0.,2.,4.,7.])
    monkeypatch.setattr(_measure.time,'perf_counter',lambda:next(clock))
    result=_measure.measure(lambda:events.append('step'),lambda:events.append('sync'),1,2)
    assert result['latency_seconds']==[2.,3.] and result['total_seconds']==5.
    assert events==['step','sync','sync','step','sync','sync','step','sync']
    with pytest.raises(ValueError):_measure.measure(lambda:None,lambda:None,0,0)


def test_measurement_reports_p90(monkeypatch):
    clock=iter([0.,2.,4.,7.])
    monkeypatch.setattr(_measure.time,'perf_counter',lambda:next(clock))
    result=_measure.measure(lambda:None,lambda:None,0,2)
    assert result['latency_seconds']==[2.,3.] and result['p90_seconds']==3.0


def benchmark_args(**overrides):
    options=dict(samples=100,classes=10,labels=4,batch_size=2,sequence_length=8,
                 vocab_size=50,images=3,channels=1,image_size=16,seed=7)
    options.update(overrides)
    return SimpleNamespace(**options)


def test_benchmark_workloads_repeat_with_seeded_dtypes_and_shapes():
    args=benchmark_args()
    for task in benchmark_cuda.TASKS:
        first=benchmark_cuda.numpy_workload(task,args)
        second=benchmark_cuda.numpy_workload(task,args)
        for left,right in zip(first[:2],second[:2]):
            assert left.dtype==right.dtype
            assert np.array_equal(left,right)
        assert first[2]>0 and first[3] in ('samples','tokens','images')
    preds,target,units,unit=benchmark_cuda.numpy_workload('accuracy',args)
    assert preds.shape==(100,10) and preds.dtype==np.float32
    assert target.shape==(100,) and target.dtype==np.int64
    preds,target,units,unit=benchmark_cuda.numpy_workload('perplexity',args)
    assert preds.shape==(2,8,50) and target.shape==(2,8) and units==16


def test_benchmark_rejects_results_on_another_device():
    benchmark_cuda.check_result_device(SimpleNamespace(device='cuda:0'),'cuda')
    benchmark_cuda.check_result_device({'row':SimpleNamespace(device='cuda')},'cuda')
    with pytest.raises(RuntimeError,match='requested device'):
        benchmark_cuda.check_result_device(SimpleNamespace(device='cpu'),'cuda')
    with pytest.raises(RuntimeError,match='requested device'):
        benchmark_cuda.check_result_device({'row':SimpleNamespace(device='cpu')},'cuda')


def test_runtime_context_sets_device_and_rejects_fallback(monkeypatch):
    events=[];counts=iter([0,1])
    class Var:pass
    @contextmanager
    def scope(**kwargs):
        events.append(kwargs)
        yield
        events.append('closed')
    jt=SimpleNamespace(Var=Var,runtime=SimpleNamespace(scope=scope),sync_all=lambda:None,
                       core=SimpleNamespace(backend_fallback_count=lambda:next(counts)))
    torch=SimpleNamespace(Tensor=Var)
    monkeypatch.setitem(sys.modules,'jittor',jt);monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setattr(_runtime,'prepare',lambda *args:(torch,'cpu',{}))
    with pytest.raises(RuntimeError,match='fallback occurred'):
        with _runtime.runtime_context('jittor','cpu'):pass
    assert events[0]=={'use_cuda':0,'backend_fallback':'error'}


def test_runtime_context_can_keep_default_device_on_cpu_for_cuda(monkeypatch):
    default_calls=[];counts=iter([0,0])
    class Var:pass
    @contextmanager
    def scope(**kwargs):
        yield
    jt=SimpleNamespace(Var=Var,runtime=SimpleNamespace(scope=scope),sync_all=lambda:None,
                       core=SimpleNamespace(backend_fallback_count=lambda:next(counts)))
    torch=SimpleNamespace(Tensor=Var,set_default_device=lambda dev:default_calls.append(dev),
                          cuda=SimpleNamespace(synchronize=lambda:None))
    monkeypatch.setitem(sys.modules,'jittor',jt);monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setattr(_runtime,'prepare',lambda *args:(torch,'cuda',{}))
    with _runtime.runtime_context('jittor','cuda',set_default_device=False):
        pass
    assert default_calls==[]


def test_unimplemented_device_is_rejected_before_import():
    with pytest.raises(ValueError,match='CPU/CUDA'):
        with _runtime.runtime_context('jittor','rocm'):pass


def passing_record():
    config=json.loads((ROOT/'compatibility.json').read_text())
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    case=json.loads((ROOT/'support/scope.json').read_text())['cases'][0]
    node=case['official_paths'][0]+'::test_example'
    record=dict(backend='jittor',device='cpu',upstream_commit=lock['commit'],exit_code=0,
                collection_errors=[],fallback_before=0,fallback_after=0,collected=[node],
                versions={config['package']:config['version'],'jittor':config['framework_source']['version'],'jittor-compat':config['framework_source']['version']},tensor_device='cpu',hardware='test CPU',
                runtime_files_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')},
                framework_source_commit=config['framework_source']['commit'],
                reports=[dict(nodeid=node,when=stage,outcome='passed',wasxfail=None) for stage in ('setup','call','teardown')])
    return record,case,lock


@pytest.mark.parametrize('fault',['skip','xfail','teardown','collect-only','fallback','device','source','version'])
def test_incomplete_or_foreign_evidence_cannot_grant_support(fault):
    record,case,lock=passing_record()
    if fault=='skip':record['reports'][1]['outcome']='skipped'
    elif fault=='xfail':record['reports'][1]['wasxfail']='expected'
    elif fault=='teardown':record['reports'][2]['outcome']='failed'
    elif fault=='collect-only':record['reports']=[]
    elif fault=='fallback':record['fallback_after']=1
    elif fault=='device':record['device']='cuda'
    elif fault=='source':record['upstream_commit']='b'*40
    elif fault=='version':record['versions']={}
    with pytest.raises(ValueError):support_matrix.validate_evidence(record,case,'cpu',lock)


def test_complete_evidence_is_bounded_to_executed_nodes():
    record,case,lock=passing_record()
    assert support_matrix.validate_evidence(record,case,'cpu',lock)==record['collected']


def test_result_paths_cannot_overwrite_or_pollute_checkout(tmp_path):
    path=tmp_path/'result.json';path.write_text('{}')
    with pytest.raises(FileExistsError):_runtime.outside_output(path)
    with pytest.raises(ValueError):_runtime.outside_output(ROOT/'result.json')


def test_unknown_official_path_is_rejected():
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    with pytest.raises(ValueError):run_upstream_tests.select_nodes(lock,'smoke',['../tests/test_contracts.py'])


def test_lazy_results_survive_until_synchronization():
    import weakref
    refs=[]
    class Lazy:pass
    def step():
        result=Lazy();refs.append(weakref.ref(result));return result
    def sync():
        if refs and len(refs)>seen[0]:
            assert refs[-1]() is not None
            seen[0]=len(refs)
    seen=[0]
    _measure.measure(step,sync,2,3)
    assert seen==[5] and all(ref() is None for ref in refs)

@pytest.mark.parametrize('outcome,xfail',[('skipped',None),('passed','expected'),('failed',None)])
def test_runner_rejects_all_skip_or_xfail(outcome,xfail):
    assert not run_upstream_tests.has_passing_call([dict(when='setup',outcome='passed'),dict(when='call',outcome=outcome,wasxfail=xfail)])


def test_missing_teardown_cannot_grant_support():
    record,case,lock=passing_record();record['reports'].pop()
    with pytest.raises(ValueError,match='teardown'):
        support_matrix.validate_evidence(record,case,'cpu',lock)

@pytest.mark.parametrize('fault',['placement','hardware','core-version','runtime-hash'])
def test_device_source_and_framework_identity_are_bound(fault):
    record,case,lock=passing_record()
    if fault=='placement':record['tensor_device']='cuda:0'
    elif fault=='hardware':record['hardware']=''
    elif fault=='core-version':record['versions']['jittor']='wrong'
    elif fault=='runtime-hash':record['runtime_files_sha256']={}
    with pytest.raises(ValueError):support_matrix.validate_evidence(record,case,'cpu',lock)


def test_official_capabilities_refresh_without_promoting_or_erasing():
    import feature_inventory
    _,catalog=upstream_inventory.check()
    scope=json.loads((ROOT/'support/scope.json').read_text())
    fresh=feature_inventory.refresh(scope,catalog)
    assert fresh==scope and len(fresh['upstream_features'])>100
    row=fresh['upstream_features'][0]
    row['limitations']='Explicitly reviewed limitation'
    row['backends']['cpu']={'status':'bounded_pass','run_id':'keep-me'}
    updated=feature_inventory.refresh(fresh,catalog)
    assert updated['upstream_features'][0]['backends']['cpu']['run_id']=='keep-me'
    assert updated['upstream_features'][0]['limitations']==row['limitations']
    fresh['upstream_features'].pop()
    restored=feature_inventory.refresh(fresh,catalog)
    assert all(c['status']=='unverified' for c in restored['upstream_features'][-1]['backends'].values())
    assert restored!=fresh


def test_disappearing_capability_needs_explicit_review():
    import feature_inventory
    _,catalog=upstream_inventory.check()
    scope=json.loads((ROOT/'support/scope.json').read_text())
    scope['upstream_features'].append(dict(id='upstream:removed'))
    with pytest.raises(ValueError,match='disappeared'):
        feature_inventory.refresh(scope,catalog)


def test_official_capability_claim_uses_existing_evidence_gate():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,_=upstream_inventory.check()
    scope['upstream_features'][0]['backends']['cpu']={'status':'bounded_pass','run_id':'invented'}
    with pytest.raises(ValueError,match='execution record'):
        support_matrix.validate(scope,results,lock)


def test_generated_matrix_displays_capability_limitations():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,catalog=upstream_inventory.check()
    row=scope['upstream_features'][0].copy()
    row['group']='examples'
    row['limitations']='requires explicit review'
    scope['upstream_features'].append(row)
    for english in (False,True):
        assert 'requires explicit review' in support_matrix.render_details(scope,results,lock,catalog,english)


@pytest.mark.parametrize('field',['sources','discovery_ids'])
def test_accepted_capability_source_changes_require_evidence_review(field):
    import feature_inventory
    _,catalog=upstream_inventory.check()
    scope=json.loads((ROOT/'support/scope.json').read_text())
    row=scope['upstream_features'][0]
    row['backends']['cpu']={'status':'bounded_pass','run_id':'existing'}
    row[field]=['previous source identity']
    with pytest.raises(ValueError,match='Accepted capability sources changed'):
        feature_inventory.refresh(scope,catalog)


@pytest.mark.parametrize('status',['unsupported','partial','invented'])
def test_unknown_capability_status_cannot_render_as_unverified(status):
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,_=upstream_inventory.check()
    scope['upstream_features'][0]['backends']['cpu']={'status':status}
    with pytest.raises(ValueError,match='invalid support status'):
        support_matrix.validate(scope,results,lock)


@pytest.mark.parametrize('english',[False,True])
def test_matrix_starts_with_tests_and_defines_acceptance_depth(english):
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,catalog=upstream_inventory.check()
    text=support_matrix.render_details(scope,results,lock,catalog,english)
    first='Unit tests and current acceptance' if english else '单测与当前验收'
    contracts='Acceptance criteria' if english else '验收标准'
    inventory='Tests and examples' if english else '单测与示例'
    assert text.index("## "+first)<text.index("## "+contracts)<text.index("## "+inventory)
    assert text.split('## ')[1].startswith(first)
    for required in ('L1','L2','L3','L4','atol/rtol','NaN/Inf','bounded_pass','fallback'):
        assert required in text
    assert ('all relevant input and parameter gradients' if english else '全部相关输入梯度与参数梯度') in text
    assert ('evidence is pending at the required depth' if english else '所需深度的证据待完成') in text
    assert ('optimizer-state trajectories' if english else '优化器状态轨迹') in text


def test_support_discovery_excludes_internal_symbols_and_helpers():
    import feature_inventory
    catalog={'entries':[{'id':kind+source,'kind':kind,'source':source,'runnable':runnable} for kind,source,runnable in [('test_module','tests/models/foo/test_foo.py',False),('example','examples/a/run.py',True),('example','examples/b/run.py',True),('example','examples/helper.py',False),('documentation','docs/run.md',True),('static_registry','src/map.py',True)]]}
    rows=feature_inventory.discover(catalog)
    assert [row['sources'][0] for row in rows]==['tests/models/foo/test_foo.py','examples/a/run.py','examples/b/run.py']
    assert len({row['id'] for row in rows})==3


def test_test_summary_never_promotes_one_pass_to_all():
    import feature_inventory
    _,catalog=upstream_inventory.check()
    scope=feature_inventory.refresh({'cases':[]},catalog)
    rows=[r for r in scope['upstream_features'] if r['group']=='tests']
    lock={'repository':'https://example.invalid','commit':'abc'}
    initial='\n'.join(feature_inventory.sections(scope,lock,True))
    assert '| [Unit tests](testing.en.md) | Unverified' in initial
    assert not any('](' in line and '/tests/' in line for line in initial.splitlines())
    rows[0]['backends']['cpu']={'status':'bounded_pass','hardware':'CPU'}
    assert '| [Unit tests](testing.en.md) | Partial' in '\n'.join(feature_inventory.sections(scope,lock,True))
    for row in rows:row['backends']['cpu']={'status':'bounded_pass','hardware':'CPU'}
    assert '| [Unit tests](testing.en.md) | Partial' in '\n'.join(feature_inventory.sections(scope,lock,True))


def test_representative_configuration_does_not_require_all_models():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,catalog=upstream_inventory.check()
    text=support_matrix.render_details(scope,results,lock,catalog,True)
    assert 'The selected configuration defines the acceptance scope' in text
    assert 'Other configurations remain unverified' in text
