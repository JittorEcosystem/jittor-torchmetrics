"""Measure selected official API workloads; results are not support claims."""
import argparse
import json
from pathlib import Path
from _measure import measure
from _runtime import runtime_context, check_tensor_device, synchronize, outside_output

def make_step(torch, selected, args):
    from torchmetrics.functional.classification import multiclass_accuracy, multiclass_f1_score
    from torchmetrics.functional.regression import mean_squared_error
    if args.task=='mse':
        predictions=torch.randn(args.samples,device=selected)
        target=torch.randn(args.samples,device=selected)
        operation=lambda:mean_squared_error(predictions,target)
    else:
        predictions=torch.randn(args.samples,args.classes,device=selected)
        target=torch.randint(0,args.classes,(args.samples,),device=selected)
        function=multiclass_accuracy if args.task=='accuracy' else multiclass_f1_score
        operation=lambda:function(predictions,target,num_classes=args.classes,average='macro')
    check_tensor_device(predictions,selected)
    check_tensor_device(target,selected)
    def step():
        result=operation()
        check_tensor_device(result,selected)
        return result
    return step

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['jittor','torch'],required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--task',choices=['accuracy', 'f1', 'mse'],default=['accuracy', 'f1', 'mse'][0])
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--iterations',type=int,default=10)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--output',required=True)
    parser.add_argument('--samples',type=int,default=4096)
    parser.add_argument('--classes',type=int,default=10)
    args=parser.parse_args()
    if args.warmup<0 or args.iterations<1:
        parser.error('warmup >= 0 and iterations >= 1 are required')
    for key in ('batch_size','input_tokens','output_tokens','samples','classes'):
        if hasattr(args,key) and getattr(args,key)<1:
            parser.error(key+' must be positive')
    output=outside_output(args.output)
    record=dict(schema_version=1,configuration=vars(args),status='running',measurement='Synchronized steady-state API calls; excludes model load, input creation and warmup; no peak-memory or cold-start measurement.')
    try:
        with runtime_context(args.backend,args.device) as (torch,selected,identity):
            record['runtime']=identity
            torch.manual_seed(args.seed)
            with torch.no_grad():
                step=make_step(torch,selected,args)
                result=measure(step,lambda:synchronize(torch,args.device),args.warmup,args.iterations)
            units=(args.batch_size*(args.output_tokens if args.task=='generate' else args.input_tokens)
                   if hasattr(args,'batch_size') else args.samples)
            result['units_per_second']=units*args.iterations/result['total_seconds']
            result['unit']='tokens' if hasattr(args,'batch_size') else 'samples'
            record['measurement_result']=result
        record['status']='completed'
    except Exception as error:
        record.update(status='failed',error=type(error).__name__+': '+str(error))
        record.pop('measurement_result',None)
        raise
    finally:
        with output.open('x') as handle:
            handle.write(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':
    main()
