import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_morphology import read_fixed

parser = argparse.ArgumentParser()
parser.add_argument('data',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--epochs',type=int,default=24)
args = parser.parse_args()
attrs = pd.read_csv(args.data/'train_attributes.csv').merge(
    pd.read_csv(args.data/'train_crop_bouquets.csv'),on='Id',validate='one_to_one').set_index('Id')
rows = []
for path in sorted(args.output.glob(f'*_fold0_{args.epochs}.csv')):
    name = path.name.split('_fold0_')[0]
    archive = read_fixed(args.output,name,0,args.epochs)
    subset = attrs.loc[archive['ids']]
    side = np.maximum(subset.x_max-subset.x_min,subset.y_max-subset.y_min)
    y = archive['targets']
    correct = archive['prob'].argmax(1)==y
    for label,mask in [('all',side>0),('standard',subset.dataset_tag.eq('standard')),('small_96',side<=96),('small_64',side<=64)]:
        scores = pd.Series(correct[mask]).groupby(y[mask]).mean()
        rows.append((name,label,int(mask.sum()),len(scores),scores.mean()))
report = pd.DataFrame(rows,columns=['method','slice','n','classes','balanced_accuracy'])
report.to_csv(args.output/'slice_scores.csv',index=False)
print(report.pivot(index='method',columns='slice',values='balanced_accuracy').to_string(float_format=lambda x:f'{x:.2%}'))
