import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from morphology import acc


def read_fixed(directory, name, fold, epochs):
    stem = directory / f'{name}_fold{fold}_{epochs}'
    history = pd.read_csv(stem.with_suffix('.csv'))
    if history.epoch.iloc[-1] != epochs:
        raise ValueError(f'Incomplete training in {stem}')
    path = stem.with_suffix('.final.npz')
    archive = np.load(path if path.is_file() else stem.with_suffix('.best.npz'))
    targets = archive['targets']
    for col,key in [('plain_ba','plain'),('adjusted_ba','prob'),('reranked_ba','reranked')]:
        assert np.isclose(history.iloc[-1][col],acc(targets,archive[key])), (name,col)
    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--epochs',type=int,default=48)
    parser.add_argument('--folds',type=int,nargs='+',default=[0])
    args = parser.parse_args()
    all_rows = []
    here = Path(__file__).parent
    for fold in args.folds:
        reference = None
        available = {}
        if fold == 0:
            names = [s+'compact_rgb_112_fold0_300ep' for s in ('','bouquet_','color_bouquet_','color_intermediate_multiscale_bouquet_')]
            names.append('wide_64steps_batch12_bouquet_rgb_112_fold0_60ep')
            arrays = [np.load(here/(name+'.logits.npz')) for name in names]
            ids = arrays[0]['ids']
            targets = arrays[0]['targets']
            assert all(np.array_equal(ids,a['ids']) and np.array_equal(targets,a['targets']) for a in arrays)
            reference = np.mean([softmax(a['logits']-a['adjustment'],1) for a in arrays],0)
            score = acc(targets,reference)
            all_rows.append((fold,'previous_ensemble',score,score,score,score,score))
        for path in sorted(args.directory.glob(f'*_fold{fold}_{args.epochs}.csv')):
            name = path.name.split('_fold')[0]
            try:
                a = read_fixed(args.directory,name,fold,args.epochs)
            except ValueError:
                continue
            target, p, rerank = a['targets'], a['prob'], a['reranked']
            native = [acc(target,a[key]) for key in ('plain','prob','reranked')]
            available[name] = (target, a['ids'], rerank if name in ('rerank','combined') else p)
            blended, reranked_ref = np.nan,np.nan
            if reference is not None:
                assert np.array_equal(target,targets) and np.array_equal(a['ids'],ids)
                blended = acc(target,0.8*reference+0.2*(rerank if name in ('rerank','combined') else p))
                if name in ('rerank','combined'):
                    shortlist = np.argsort(reference,axis=1)[:,-3:]
                    ratio = np.take_along_axis(rerank / p.clip(1e-8),shortlist,1)
                    updated = reference.copy()
                    np.put_along_axis(updated,shortlist,np.take_along_axis(reference,shortlist,1)*ratio,1)
                    reranked_ref = acc(target,updated)
            all_rows.append((fold,name,*native,blended,reranked_ref))
        for recipes in (('type','parts'), ('parts','ssl'), ('type','parts','ssl'),
                        ('type','parts','ssl','teacher','pairs','rerank','catalog','combined')):
            if not all(name in available for name in recipes):
                continue
            group = [available[name] for name in recipes]
            target, sample_ids, _ = group[0]
            assert all(np.array_equal(target,y) and np.array_equal(sample_ids,i) for y,i,_ in group)
            p = np.mean([prob for _,_,prob in group],0)
            blended = acc(target,0.8*reference+0.2*p) if reference is not None else np.nan
            native = acc(target,p)
            all_rows.append((fold,'+'.join(recipes),native,native,native,blended,np.nan))
    table = pd.DataFrame(all_rows,columns=['fold','method','plain_ba','adjusted_ba','reranked_ba','blend_with_previous','shared_candidates_rerank_previous'])
    path = args.directory / f'summary_{args.epochs}.csv'
    table.to_csv(path,index=False)
    print(table.to_string(index=False,float_format=lambda x:f'{x:.2%}'))


if __name__ == '__main__':
    main()
