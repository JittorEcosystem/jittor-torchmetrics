LIBRARY='torchmetrics'
"""Derive reviewable capability rows from hash-verified official inputs only."""
import copy
from collections import defaultdict

BACKENDS=('cpu','cuda','rocm','ascend')

def discover(catalog):
    rows=[]
    for entry in catalog['entries']:
        source=entry['source']
        if entry['kind']=='test_module':
            group='tests';kind='test';paths=[source]
        elif entry['kind']=='example' and entry.get('runnable') and source.endswith('.py'):
            group='examples';kind='example';paths=[]
        else:continue
        name=source.rsplit('/',1)[-1].removesuffix('.py')
        label=name+' — '+source
        rows.append(dict(id='official:'+kind+':'+source,group=group,
                         title={'zh':label,'en':label},sources=[source],
                         discovery_ids=[entry['id']],official_paths=paths))
    return sorted(rows,key=lambda row:(row['group']!='tests',row['sources'][0]))

def refresh(scope,catalog):
    discovered=discover(catalog)
    existing=scope.get('upstream_features',[])
    old={row['id']:row for row in existing}
    if len(old)!=len(existing):raise ValueError('Duplicate capability rows')
    wanted={row['id'] for row in discovered}
    if set(old)-wanted:raise ValueError('Official capabilities disappeared; explicitly review and remove stale rows')
    result=copy.deepcopy(scope);rows=[]
    for feature in discovered:
        row=copy.deepcopy(old.get(feature['id'],dict(backends={d:dict(status='unverified') for d in BACKENDS},limitations='')))
        if any(claim['status']=='bounded_pass' for claim in row['backends'].values()):
            if any(row.get(field)!=feature[field] for field in ('sources','discovery_ids')):
                raise ValueError('Accepted capability sources changed; explicitly review evidence before refreshing')
        # Explicit test mappings belong to maintenance evidence; discovery never erases them.
        paths=row.get('official_paths',[])
        row.update(feature)
        row['official_paths']=sorted(set(paths)|set(feature['official_paths']))
        rows.append(row)
    result['upstream_features']=rows
    return result

def sections(scope,lock,english):
    tests=[row for row in scope['upstream_features'] if row['group']=='tests']
    examples=[row for row in scope['upstream_features'] if row['group']=='examples']
    def cell(claim):
        if claim['status']=='supported':
            return ('Verified: ' if english else '已验证：')+claim.get('hardware','')
        return (('Listed nodes only: ' if english else '仅列出节点：')+claim.get('hardware','')) if claim['status']=='bounded_pass' else ('Unverified' if english else '未验证')
    cells=[]
    for device in BACKENDS:
        passed=sum(row['backends'][device]['status']=='bounded_pass' for row in tests)
        if passed:value='Partial' if english else '部分'
        else:value='Unverified' if english else '未验证'
        cells.append(value)
    suffix='.en' if english else ''
    lines=['## '+('Tests and examples' if english else '单测与示例'),'',
           ('Test aggregation uses official candidate evidence only; host/reference runs do not count. Acceptance remains limited to recorded nodes and assertions; details and commands are in the testing guide.' if english else '单测汇总仅依据官方候选端证据，host/原生参考运行不计入。验收范围仍限于记录的节点及断言；细节和命令见测试指南。'),'',
           '| '+('Item' if english else '项目')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|',
           '| ['+('Unit tests' if english else '单测')+'](testing'+suffix+'.md) | '+' | '.join(cells)+' |']
    for row in examples:
        source=row['sources'][0]
        label='['+row['title']['en' if english else 'zh']+']('+lock['repository']+'/blob/'+lock['commit']+'/'+source+')'
        if row.get('limitations'):label+='<br>'+row['limitations'].replace('|','/').replace('\n',' ')
        lines.append('| '+label+' | '+' | '.join(cell(row['backends'][device]) for device in BACKENDS)+' |')
    return lines+['']
