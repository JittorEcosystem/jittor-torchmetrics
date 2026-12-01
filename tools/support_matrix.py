"""Render one bilingual support table from source-bound execution records."""
import argparse
import hashlib
import json
from pathlib import Path
from upstream_inventory import check, ROOT
from feature_inventory import refresh, sections

DEVICES=('cpu','cuda','rocm','ascend')
TORCH_DEVICES={'ascend':'npu'}
def tensor_device_matches(value,device):
    return bool(value) and value.split(':')[0]==TORCH_DEVICES.get(device,device)

def validate_example_evidence(record, case, device, lock):
    if record.get('kind')!='example':
        raise ValueError('example claim needs an example execution record')
    if record.get('backend')!='jittor' or record.get('device')!=device:
        raise ValueError('evidence backend/device differs from claim')
    if record.get('upstream_commit')!=lock['commit']:
        raise ValueError('evidence has a different upstream commit')
    config=json.loads((ROOT/'compatibility.json').read_text())
    if record.get('framework_source_commit')!=config['framework_source']['commit']:
        raise ValueError('framework source differs from the declared integration')
    if record.get('versions',{}).get(config['package'])!=config['version']:
        raise ValueError('integration package version differs')
    for name in ('jittor','jittor-compat'):
        if record.get('versions',{}).get(name)!=config['framework_source']['version']:
            raise ValueError('framework package version differs')
    expected={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')}
    if record.get('runtime_files_sha256')!=expected:
        raise ValueError('integration source hashes differ')
    if not tensor_device_matches(record.get('tensor_device',''),device) or not record.get('hardware'):
        raise ValueError('measured device or hardware identity differs')
    if record.get('exit_code')!=0 or record.get('error'):
        raise ValueError('example did not complete successfully')
    if record.get('fallback_before') is None or record.get('fallback_after')!=record['fallback_before']:
        raise ValueError('evidence has no verified zero-fallback interval')
    if record.get('upstream_example')!=case['sources'][0]:
        raise ValueError('example record does not belong to this task')
    script=record.get('script','')
    if not script.startswith('examples/') or not (ROOT/script).is_file():
        raise ValueError('example script is not a repository example')
    if record.get('script_sha256')!=hashlib.sha256((ROOT/script).read_bytes()).hexdigest():
        raise ValueError('example script bytes changed after execution')
    assertions=record.get('assertions') or []
    if not assertions or any(not isinstance(a.get('values'),dict) or not a['values'] for a in assertions):
        raise ValueError('example produced no metric assertions')
    reference=record.get('reference') or {}
    if reference.get('backend')!='torch' or reference.get('device')!=device:
        raise ValueError('example acceptance needs a native-PyTorch reference on the same device')
    if reference.get('script_sha256')!=record['script_sha256'] or not reference.get('assertions'):
        raise ValueError('reference does not cover the same example bytes')
    comparison=record.get('comparison') or []
    if len(comparison)!=len(assertions) or not all(row.get('passed') and row.get('values') for row in comparison):
        raise ValueError('example differs from the native reference beyond declared tolerance')
    return [script]

def validate_evidence(record, case, device, lock):
    if record.get('kind')=='example':
        return validate_example_evidence(record, case, device, lock)
    if record.get('backend')!='jittor' or record.get('device')!=device:
        raise ValueError('evidence backend/device differs from claim')
    if record.get('upstream_commit')!=lock['commit']:
        raise ValueError('evidence has a different upstream commit')
    config=json.loads((ROOT/'compatibility.json').read_text())
    if record.get('framework_source_commit')!=config['framework_source']['commit']:
        raise ValueError('framework source differs from the declared integration')
    if record.get('versions',{}).get(config['package'])!=config['version']:
        raise ValueError('integration package version differs')
    for name in ('jittor','jittor-compat'):
        if record.get('versions',{}).get(name)!=config['framework_source']['version']:
            raise ValueError('framework package version differs')
    expected={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')}
    if record.get('runtime_files_sha256')!=expected:
        raise ValueError('integration source hashes differ')
    if not tensor_device_matches(record.get('tensor_device',''),device) or not record.get('hardware'):
        raise ValueError('measured device or hardware identity differs')
    if record.get('exit_code')!=0 or record.get('collection_errors'):
        raise ValueError('evidence did not complete successfully')
    if record.get('fallback_before') is None or record.get('fallback_after')!=record['fallback_before']:
        raise ValueError('evidence has no verified zero-fallback interval')
    if any(r['outcome']!='passed' or r.get('wasxfail') for r in record.get('reports',[])):
        raise ValueError('skips, failures and expected failures cannot grant acceptance')
    calls={r['nodeid'] for r in record.get('reports',[]) if r['when']=='call' and r['outcome']=='passed'}
    selected=set(record.get('collected',[]))
    if not selected or calls!=selected:
        raise ValueError('collected and passing nodes differ')
    for node in selected:
        phases=[r['when'] for r in record['reports'] if r['nodeid']==node]
        if sorted(phases)!=['call','setup','teardown']:
            raise ValueError('each node requires successful setup, call and teardown')
    prefixes=case['official_paths']
    if not prefixes or any(not any(n.split('::',1)[0]==p for p in prefixes) for n in selected):
        raise ValueError('executed nodes do not belong to this scenario')
    if not record.get('versions') or not record.get('tensor_device'):
        raise ValueError('runtime identity is missing')
    return sorted(calls)

def unit_selection(device=None):
    path=ROOT/'support/unit-selection.json'
    if not path.is_file():
        return None
    data=json.loads(path.read_text())
    if isinstance(data.get('devices'),dict):
        if device is None:
            return data
        entry=data['devices'].get(device)
        return dict(entry,device=device) if entry is not None else None
    if device is not None and data.get('device')!=device:
        return None
    return data

def recorded_unit_selections(results):
    entries={}
    legacy=results.get('unit_selection')
    if isinstance(legacy,dict) and legacy.get('device'):
        entries[legacy['device']]=legacy
    multi=results.get('unit_selections')
    if isinstance(multi,dict):
        for dev,entry in multi.items():
            if isinstance(entry,dict):
                entries[dev]=dict(entry,device=entry.get('device',dev))
    return entries

def validate_unit_selection(results):
    for dev,selection in recorded_unit_selections(results).items():
        if selection.get('device')!=dev:
            raise ValueError('unit selection device key mismatch')
        run=results['official_runs'].get(selection.get('run_id'))
        if run is None:
            raise ValueError('unit selection has no execution record')
        if run.get('backend')!='jittor' or run.get('device')!=selection.get('device') or run.get('exit_code')!=0:
            raise ValueError('unit selection record is not a passing candidate run')
        if set(run.get('collected',[]))!=set(selection.get('nodes',[])):
            raise ValueError('unit selection nodes differ from the execution record')

def validate(scope, results, lock):
    for case in scope['cases']+scope.get('upstream_features',[]):
        if any(path not in lock['files'] or not path.startswith('tests/') for path in case['official_paths']):
            raise ValueError('Unknown original test mapping')
        if set(case['backends'])!=set(DEVICES):
            raise ValueError('scenario must list every hardware backend')
        for device,claim in case['backends'].items():
            if claim['status'] not in ('unverified','bounded_pass','supported'):
                raise ValueError('invalid support status')
            if claim['status'] in ('bounded_pass','supported'):
                run=results['official_runs'].get(claim.get('run_id'))
                if run is None:
                    raise ValueError('accepted claim has no execution record')
                nodes=validate_evidence(run,case,device,lock)
                if nodes!=claim.get('test_nodes') or claim.get('hardware')!=run['hardware']:
                    raise ValueError('claim exceeds evidence or hardware identity is missing')

def acceptance_criteria(english=False):
    if english:
        return [
            '## Acceptance criteria and status meanings', '',
            '**Unverified** means evidence is pending at the required depth. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim).', '',
            '| Depth | Required evidence |', '|---|---|',
            '| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |',
            '| L1: execution | The actual official API completes without errors on the claimed device. |',
            '| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss as applicable; metrics require outputs and accumulated state. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |',
            '| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |',
            '| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |', '',
            '**Every applicable level requires device placement and zero fallback.** Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. Record placement for each node and subprocess.', '',
            '`bounded_pass` means the recorded nodes passed their official assertions.', '',
            '`supported` means the declared representative configuration is fully covered and passed; other unselected configurations remain unverified.', '',
        ]
    return [
        '## 验收标准与状态含义', '',
        '**未验证**表示所需深度的证据待完成。**失败**表示实际执行违反了声明的断言；**阻塞**表示前置条件阻止执行；**不适用**必须写明场景理由（例如纯推理声明不要求反向）。', '',
        '| 深度 | 所需证据 |', '|---|---|',
        '| Host | 仅工具、fixture、元数据与打包契约，不是数值或设备验收。 |',
        '| L1：可执行 | 在声明设备上真实调用官方 API，完成且无错误。 |',
        '| L2：数值一致 | 独立原生 PyTorch 参考使用相同上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype 和设备。按场景比较前向输出/logits/loss；指标库比较输出与累积状态。可微或训练声明还必须比较全部相关输入梯度与参数梯度，包括 None/零/NaN/Inf 语义一致。逐 dtype 声明 atol/rtol，不要求逐位相等；纯推理的反向可注明理由后标为不适用。 |',
        '| L3：可训练 | 在 L2 基础上比较多步 loss、参数与优化器状态轨迹；声明保存/恢复能力时，还需验证 save/reload 后继续训练。单次前向反向或仅 loss 下降不足。 |',
        '| L4：性能验收 | 满足所需正确性深度，再用真实规模任务、同步预热测量、峰值内存、独立基线和预先声明的阈值验收；只有计时结果不足。 |', '',
        '**各适用等级都要求真实设备 placement 与零 fallback。**CPU 对比原生 CPU；CUDA、ROCm、Ascend 分别绑定具体实测硬件。记录每个测试节点及子进程的真实设备。', '',
        '`bounded_pass` 表示记录中的节点通过其官方断言。', '',
        '`supported` 表示声明的代表配置已完整覆盖并通过，未选择的其他配置保持未验证。', '',
    ]

def render_details(scope, results, lock, catalog, english=False):
    suffix='.en' if english else ''
    host=results.get('host',{})
    runs=results['official_runs']
    node_count=sum(len(set(run.get('collected',[]))) for run in runs.values())
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'',
           '[中文](support.md) · [English](support.en.md)','',
           '## '+('Unit tests and current acceptance' if english else '单测与当前验收'),'',
           (f"Recorded host: {host.get('passed',0)} passed, {host.get('skipped',0)} skipped. Controlled fixtures, package/import boundaries and tool negative tests only; no numerical or device acceptance." if english else f"已记录 Host：{host.get('passed',0)} 项通过、{host.get('skipped',0)} 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试，不是数值或设备验收。"),'',
           (f'Official candidate records: {len(runs)}; recorded node executions: {node_count}.' if english else f'官方候选端记录：{len(runs)} 份；记录内节点执行数：{node_count}。'),'']
    if results.get('reference_checks'):
        ref=results['reference_checks']
        lines += [(f"Native reference only: {ref.get('passed',0)} official nodes passed." if english else f"仅原生参考：{ref.get('passed',0)} 个官方节点通过。"),'']
    lines += [('Run `python tools/run_host_tests.py`; use [testing and reproduction commands](testing'+suffix+'.md) for official executions and their limits.' if english else '执行 `python tools/run_host_tests.py`；官方测试与复现命令及边界见[测试与验证](testing'+suffix+'.md)。'),'']
    lines += acceptance_criteria(english)
    lines += [('**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. The selected configuration defines the acceptance scope. Other configurations remain unverified; partial verification records the covered configurations.' if english else '**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。以选定配置为验收范围。其他配置保持未验证；部分验证记录已覆盖的配置。'),'']
    lines += sections(scope,lock,english)
    return '\n'.join(lines)

def report_inputs(scope):
    from validation_report import make_tasks
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    names=json.loads((ROOT/'support/tasks.json').read_text())
    return make_tasks(scope,lock,names)

def render(scope, results, lock, catalog, english=False):
    from validation_report import support
    return support(report_inputs(scope),results,english)

def render_validation(scope, results, lock, catalog, english=False):
    from validation_report import validation
    return validation(report_inputs(scope),results,english)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update',action='store_true')
    parser.add_argument('--record',type=Path,help='import one completed external evidence JSON')
    parser.add_argument('--case')
    parser.add_argument('--device',choices=DEVICES)
    parser.add_argument('--hardware',help='concrete measured chip/model, not a vendor family')
    args=parser.parse_args()
    lock,catalog=check()
    scope_path=ROOT/'support/scope.json';results_path=ROOT/'support/results.json'
    scope=json.loads(scope_path.read_text());results=json.loads(results_path.read_text())
    refreshed=refresh(scope,catalog)
    if not args.update and not args.record and refreshed!=scope:
        raise ValueError('Official capability rows missing or stale; regenerate and review')
    scope=refreshed
    if args.record:
        if not args.case or not args.device or not args.hardware:
            parser.error('--record needs --case, --device and --hardware')
        case=next(c for c in scope['cases']+scope['upstream_features'] if c['id']==args.case)
        raw=args.record.read_bytes();record=json.loads(raw)
        nodes=validate_evidence(record,case,args.device,lock)
        if args.hardware!=record['hardware']:
            raise ValueError('hardware label must equal measured hardware identity')
        run_id=case['id']+':'+args.device
        record['raw_sha256']=hashlib.sha256(raw).hexdigest()
        results['official_runs'][run_id]=record
        # A validated example record covers the whole declared representative
        # configuration, so the claim is Verified rather than listed-nodes only.
        status='supported' if record.get('kind')=='example' else 'bounded_pass'
        selection=unit_selection(args.device)
        declared=(record.get('kind')!='example' and selection is not None
                  and selection.get('device')==args.device
                  and set(selection.get('files',[]))==set(case['official_paths'])
                  and set(selection.get('nodes',[]))==set(nodes))
        if declared:
            status='supported'
            entries=recorded_unit_selections(results)
            entries[args.device]=dict(device=args.device,run_id=run_id,
                                      nodes=sorted(nodes),files=list(selection['files']),
                                      scope=selection.get('unselected',''))
            results.pop('unit_selection',None)
            results['unit_selections']=entries
        claim=dict(status=status,run_id=run_id,hardware=args.hardware,test_nodes=nodes)
        if record.get('kind')=='example':
            claim['selection']=dict(script=record['script'],upstream_example=record['upstream_example'],
                                    metrics=[row['metric'] for row in record['assertions']],
                                    reference='native torch '+args.device)
        case['backends'][args.device]=claim
        validate(scope,results,lock)
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n')
        results_path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    validate(scope,results,lock)
    validate_unit_selection(results)
    if args.update:
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n')
    for english in (False,True):
        path=ROOT/'docs'/('support.en.md' if english else 'support.md')
        content=render(scope,results,lock,catalog,english)
        if args.update or args.record:path.write_text(content)
        elif path.read_text()!=content:raise ValueError('support page is stale; regenerate with --update')
        path=ROOT/'docs'/('validation.en.md' if english else 'validation.md');content=render_validation(scope,results,lock,catalog,english)
        if args.update or args.record:path.write_text(content)
        elif not path.exists() or path.read_text()!=content:raise ValueError('validation page is stale; regenerate with --update')
    print('Support source/evidence/table consistency verified')

if __name__=='__main__':main()
