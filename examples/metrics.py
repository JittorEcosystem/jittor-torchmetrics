"""Use official APIs in a verified candidate or independent reference runtime."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from _runtime import runtime_context

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--backend',choices=['jittor','torch'],default='jittor')
parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
args=parser.parse_args()
with runtime_context(args.backend,args.device) as (torch,device,identity):
    from torchmetrics.functional.classification import binary_accuracy,binary_f1_score
    from torchmetrics.functional.regression import mean_squared_error
    predictions=torch.tensor([0.1,0.8,0.7,0.2],device=device)
    target=torch.tensor([0,1,0,0],device=device)
    print({'accuracy':binary_accuracy(predictions,target).item(),
           'f1':binary_f1_score(predictions,target).item(),
           'mse':mean_squared_error(predictions,target.float()).item()})
