"""Metrics over fixed full candidate pools; chunk queries, not candidate sets."""
import torch
from models.objectives import geometry_metrics


def classification_report(predictions, targets, classes):
    if predictions.shape != targets.shape: raise ValueError('Prediction/target length mismatch')
    matrix = torch.bincount(targets*len(classes)+predictions, minlength=len(classes)**2).reshape(len(classes),len(classes))
    support = matrix.sum(1)
    accuracies = matrix.diag().float()/support.clamp_min(1)
    return {'n':int(support.sum()), 'accuracy':float(matrix.diag().sum()/support.sum().clamp_min(1)),
            'macro_accuracy':float(accuracies[support>0].mean()) if (support>0).any() else None,
            'per_class':{c:{'n':int(support[j]),'accuracy':float(accuracies[j]) if support[j]>0 else None} for j,c in enumerate(classes)},
            'confusion_matrix':matrix.tolist()}


def retrieval(query, candidate, query_ids, candidate_ids, chunk_size=128, absolute_cosine=False):
    if len(query)!=len(query_ids) or len(candidate)!=len(candidate_ids): raise ValueError('ID length mismatch')
    if not set(query_ids).issubset(set(candidate_ids)): raise ValueError('Query without positive candidate')
    # Stable tie breaking by candidate order; multiple views of one object are positives.
    codes={v:i for i,v in enumerate(sorted(set(query_ids)|set(candidate_ids)))}
    qi=torch.tensor([codes[v] for v in query_ids],device=query.device)
    ci=torch.tensor([codes[v] for v in candidate_ids],device=query.device)
    hits={k:0 for k in [1,5,10]}
    for start in range(0,len(query),chunk_size):
        scores=query[start:start+chunk_size] @ candidate.T
        if absolute_cosine:
            scores = scores.abs()  # Same ordering as -sqrt(1-cosine**2); avoids sqrt roundoff ties.
        order=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:min(10,len(candidate))]
        correct=ci[order]==qi[start:start+chunk_size,None]
        for k in hits: hits[k]+=int(correct[:,:min(k,len(candidate))].any(1).sum())
    return {f'R@{k}':v/len(query) for k,v in hits.items()}


def embedding_report(t, i, p, ids, native_scorer=None):
    result={name:retrieval(a,b,ids,ids) for name,a,b in
            [('text_to_point',t,p),('point_to_text',p,t),('image_to_point',i,p),('point_to_image',p,i)]}
    # Additive scorer's text-image term is constant for a fixed (T,I) query.
    if native_scorer == 'gram_volume':
        result['pairwise_gram'] = {name: retrieval(a,b,ids,ids,absolute_cosine=True) for name,a,b in
            [('text_to_point',t,p),('point_to_text',p,t),('image_to_point',i,p),('point_to_image',p,i)]}
        result['pairwise_gram_note'] = 'Unit-normalized features; abs(cosine) ranking is equivalent to negative two-vector Gram volume. Same candidate IDs and pools as cosine.'
    result['joint_cosine_sum_to_point']=retrieval(t+i,p,ids,ids)
    result['joint_mip_to_point']=retrieval(t*i,p,ids,ids)
    if native_scorer in ('gram_volume','triangle_area'):
        from models.objectives import geometric_point_scores
        hits={k:0 for k in (1,5,10)}
        codes={v:n for n,v in enumerate(sorted(set(ids)))}
        encoded=torch.tensor([codes[v] for v in ids],device=t.device)
        for start in range(0,len(t),128):
            scores=geometric_point_scores(t[start:start+128],i[start:start+128],p,native_scorer)
            order=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:min(10,len(p))]
            correct=encoded[order]==encoded[start:start+128,None]
            for k in hits:hits[k]+=int(correct[:,:min(k,len(p))].any(1).sum())
        result['joint_native_to_point']={f'R@{k}':v/len(t) for k,v in hits.items()}
        result['native_scorer']=native_scorer
    # O(ND) geometry on full data; negative cosine computed without NxN allocation.
    with torch.no_grad():
        center=(t+i+p)/3
        g={'centroid_dispersion':float(sum((v-center).square().sum(-1) for v in [t,i,p]).mean())}
        for name,a,b in [('ti',t,i),('tp',t,p),('ip',i,p)]:g[f'cos/{name}']=float((a*b).sum(-1).mean())
        for name,v in [('text',t),('image',i),('point',p)]:
            g[f'variance/{name}']=float(v.var(0,unbiased=False).mean())
            singular=torch.linalg.svdvals(v-v.mean(0))
            probs=singular.square()/singular.square().sum().clamp_min(1e-12)
            g[f'effective_rank/{name}']=float(torch.exp(-(probs*probs.clamp_min(1e-12).log()).sum()))
    result['geometry']=g
    return result
