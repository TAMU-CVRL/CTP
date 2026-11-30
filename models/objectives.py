"""Explicit three-modality candidate objectives; normalized embeddings expected.

Symile full follows https://github.com/rajesh-lab/symile (all combinations).
Legacy plane-mask losses are deliberately separate from these objectives.
"""
import math
import torch
from torch.nn import functional as F


def candidate_masks(size, device=None):
    i, j, k = torch.meshgrid(*[torch.arange(size, device=device)]*3, indexing='ij')
    positive = (i == j) & (j == k)
    ti = (i == j) & ~positive
    tp = (i == k) & ~positive
    ip = (j == k) & ~positive
    return {'positive': positive, 'partial_ti': ti, 'partial_tp': tp, 'partial_ip': ip,
            'partial': ti | tp | ip, 'mismatch': (i != j) & (i != k) & (j != k)}


def score_cube(t, i, p, scorer='cosine_sum'):
    a, b, c = t @ i.T, t @ p.T, i @ p.T
    if scorer == 'cosine_sum':
        return a[:, :, None] + b[:, None, :] + c[None, :, :]
    if scorer == 'mip':
        return torch.einsum('ad,bd,cd->abc', t, i, p)
    if scorer in ('gram_volume', 'triangle_area'):
        return geometric_score(a[:, :, None], b[:, None, :], c[None, :, :], scorer)
    raise ValueError(f'Unknown scorer {scorer}')


def sampled_rowcol_indices(n, candidates, seed, device):
    """Uniform without replacement; budget prefixes nested, global RNG untouched.

    CPU permutations avoid allocating a GPU B^3 candidate tensor. Sampling overhead
    is real and must be included in end-to-end timing.
    """
    if not 2 <= candidates <= 1+(n-1)**2:
        raise ValueError('Invalid sampled rowcol candidate budget')
    generator=torch.Generator().manual_seed(seed)
    codes=torch.stack([torch.randperm((n-1)**2,generator=generator)[:candidates-1]
                       for _ in range(n)]).to(device)
    anchor=torch.arange(n,device=device)[:,None]
    j,k=codes//(n-1),codes%(n-1)
    j=j+(j>=anchor);k=k+(k>=anchor)
    return torch.cat([anchor,j],1),torch.cat([anchor,k],1)


def sampled_rowcol_loss(t,i,p,scale,candidates,seed):
    n=len(t);a,b,c=t@i.T,t@p.T,i@p.T
    ids=torch.arange(n,device=t.device)[:,None]
    losses=[];stds=[]
    for anchor in range(3):
        j,k=sampled_rowcol_indices(n,candidates,seed+anchor,t.device)
        if anchor==0: logits=a[ids,j]+b[ids,k]+c[j,k]
        elif anchor==1: logits=a[j,ids]+b[j,k]+c[ids,k]
        else: logits=a[j,k]+b[j,ids]+c[k,ids]
        logits=logits*scale
        losses.append(F.cross_entropy(logits,torch.zeros(n,device=t.device,dtype=torch.long)))
        stds.append(logits.detach().std(unbiased=False))
    return torch.stack(losses).mean(), {
        'candidates_per_anchor':t.new_tensor(float(candidates)),
        'logits/std':torch.stack(stds).mean(),
        'logits/positive':((a.diag()+b.diag()+c.diag())*scale).detach().mean(),
        'scale':torch.as_tensor(scale,device=t.device).detach()}


def chunked_rowcol_loss(t, i, p, scale, chunk_size):
    """Exact row/column objective with global negatives and bounded cube memory."""
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('rowcol_chunk_size must be a positive integer')
    n = len(t)
    a, b, c = t @ i.T, t @ p.T, i @ p.T
    positive = (a.diag() + b.diag() + c.diag()) * scale
    ids = torch.arange(n, device=t.device)
    losses = []
    for anchor in range(3):
        for start in range(0, n, chunk_size):
            q = ids[start:start + chunk_size]
            if anchor == 0:  # fixed text; other axes are image, point
                score = a[q, :, None] + b[q, None, :] + c[None, :, :]
            elif anchor == 1:  # fixed image; other axes are text, point
                score = a[:, q].T[:, :, None] + b[None, :, :] + c[q, None, :]
            else:  # fixed point; other axes are text, image
                score = a[None, :, :] + b[:, q].T[:, :, None] + c[:, q].T[:, None, :]
            row = ids[None, :, None] == q[:, None, None]
            col = ids[None, None, :] == q[:, None, None]
            logits = (score * scale).masked_fill(row ^ col, -torch.inf)
            losses.append((torch.logsumexp(logits.flatten(1), dim=1) - positive[q]).sum())
    loss = torch.stack(losses).sum() / (3 * n)
    return loss, {
        'candidates_per_anchor': t.new_tensor(float(1 + (n - 1)**2)),
        'logits/positive': positive.detach().mean(),
        'scale': torch.as_tensor(scale, device=t.device).detach(),
    }


def joint_loss(t, i, p, scale, scorer='cosine_sum', partial_weight=1.,
               random_removal=False, candidate_seed=831, max_batch=256, mask_mode="all_partial", sampled_candidates=None,
               rowcol_chunk_size=None, mask_chunk_size=None):
    from utils.config_compat import normalize_objective_options
    options = normalize_objective_options(dict(
        scorer=scorer, mask_mode=mask_mode, partial_weight=partial_weight,
        random_removal=random_removal, rowcol_chunk_size=rowcol_chunk_size,
        mask_chunk_size=mask_chunk_size, sampled_candidates=sampled_candidates))
    mask_mode = {'full': 'all_partial', 'mask': 'anchor_rowcol'}.get(options['mask_mode'], options['mask_mode'])
    rowcol_chunk_size = options.get('mask_chunk_size')
    n = len(t)
    if t.shape != i.shape or t.shape != p.shape or n < 3:
        raise ValueError('Joint training needs aligned [B,D] features with B >= 3')
    if n > max_batch and rowcol_chunk_size is None:
        raise ValueError(f'Global batch {n} exceeds explicit-cube limit {max_batch}')
    if not 0 <= partial_weight <= 1:
        raise ValueError('partial_weight must be in [0,1]')
    if random_removal and partial_weight != 1:
        raise ValueError('Random removal is a separate control; use partial_weight=1')
    if mask_mode not in ('all_partial', 'anchor_rowcol'):
        raise ValueError('Unknown mask_mode')
    if mask_mode == 'anchor_rowcol' and (partial_weight != 0 or random_removal):
        raise ValueError('anchor_rowcol requires partial_weight=0 and no random removal')
    if rowcol_chunk_size is not None:
        if mask_mode != 'anchor_rowcol' or scorer != 'cosine_sum' or sampled_candidates is not None:
            raise ValueError('Chunked loss requires exact cosine-sum anchor_rowcol without sampling')
        return chunked_rowcol_loss(t, i, p, scale, rowcol_chunk_size)
    if sampled_candidates is not None:
        if mask_mode != 'anchor_rowcol' or scorer != 'cosine_sum':
            raise ValueError('Sampling requires anchor_rowcol and cosine_sum')
        return sampled_rowcol_loss(t,i,p,scale,sampled_candidates,candidate_seed)
    raw = score_cube(t, i, p, scorer) * scale
    masks = candidate_masks(n, t.device)
    weights = torch.zeros_like(raw)
    if partial_weight == 0 and mask_mode == 'all_partial':
        weights = weights.masked_fill(masks['partial'], -torch.inf)
    elif partial_weight not in (0, 1):
        weights = weights.masked_fill(masks['partial'], math.log(partial_weight))
    ids = torch.arange(n, device=t.device)
    positive = raw[ids, ids, ids]
    losses, counts = [], []
    for anchor in range(3):
        surface = (raw+weights).movedim(anchor, 0).reshape(n, -1)
        if mask_mode == 'anchor_rowcol':
            # In this anchor's plane retain (j=k!=anchor); remove only row/column.
            anchor_ids = ids[:, None, None]
            row_ids = ids[None, :, None]
            col_ids = ids[None, None, :]
            removed = (row_ids == anchor_ids) ^ (col_ids == anchor_ids)
            surface = surface.masked_fill(removed.reshape(n, -1), -torch.inf)
        if random_removal:
            # Remove exactly the same NUMBER as partial-mask, independently per anchor.
            generator = torch.Generator(device=t.device).manual_seed(candidate_seed+anchor)
            order = torch.rand((n, n*n), device=t.device, generator=generator)
            order[ids, ids*n+ids] = torch.inf
            removed = order.argsort(dim=1)[:, :3*(n-1)]
            surface = surface.scatter(1, removed, -torch.inf)
        losses.append((torch.logsumexp(surface, dim=1)-positive).mean())
        counts.append(torch.isfinite(surface).sum(1).float().mean())
    with torch.no_grad():
        # Unmasked mass is comparable even for objectives that remove candidates.
        probabilities = raw.flatten(1).softmax(1).reshape_as(raw)
        stats = {f'raw_mass/{name}': (probabilities*mask).sum()/n
                 for name, mask in masks.items() if name != 'partial'}
        stats.update({'raw_mass/partial': (probabilities*masks['partial']).sum()/n,
                      'candidates_per_anchor': torch.stack(counts).mean(),
                      'logits/std': raw.std(unbiased=False), 'logits/positive': positive.mean(),
                      'scale': torch.as_tensor(scale,device=t.device).detach()})
    return torch.stack(losses).mean(), stats


def pairwise_loss(t, i, p, scale):
    if t.shape != i.shape or t.shape != p.shape or len(t) < 2:
        raise ValueError('Pairwise training needs aligned [B,D] features, B >= 2')
    labels = torch.arange(len(t), device=t.device)
    losses = []
    for a,b in [(t,i),(t,p),(i,p)]:
        logits = scale*(a @ b.T)
        losses.append((F.cross_entropy(logits, labels)+F.cross_entropy(logits.T, labels))/2)
    return torch.stack(losses).mean()


def geometry_metrics(t, i, p):
    with torch.no_grad():
        centroid = (t+i+p)/3
        result = {f'cos/{name}': (a*b).sum(-1).mean()
                  for name,a,b in [('ti',t,i),('tp',t,p),('ip',i,p)]}
        result['centroid_dispersion'] = sum((v-centroid).square().sum(-1) for v in [t,i,p]).mean()
        for name,v in [('text',t),('image',i),('point',p)]:
            result[f'variance/{name}'] = v.var(0, unbiased=False).mean()
        if len(t)>1:
            result['negative_cos/tp'] = ((t @ p.T).sum()-(t*p).sum())/(len(t)*(len(t)-1))
        return result


def classification_logits(text, image, point, mode='point', fusion_weight=.5, scale=1.):
    if not 0 <= fusion_weight <= 1:
        raise ValueError('fusion_weight must be in [0,1]')
    if len(image) != len(point):
        raise ValueError('Image and point sample counts must match')
    if mode == 'point': score = point @ text.T
    elif mode == 'image': score = image @ text.T
    elif mode == 'fusion': score = fusion_weight*(image @ text.T)+(1-fusion_weight)*(point @ text.T)
    else: raise ValueError(f'Unknown classification mode: {mode}')
    assert score.shape == (len(point), len(text))
    return score*scale


def mip_classification_logits(text, image, point, scale=1.):
    """Signed MIP with normalized modality embeddings; never abs/re-normalize product."""
    if image.shape != point.shape or text.ndim != 2 or image.ndim != 2 or text.shape[1] != image.shape[1]:
        raise ValueError('Need candidate text [C,D] and aligned image/point [N,D]')
    return ((image * point) @ text.T) * scale


def geometric_score(a, b, c, scorer):
    """Broadcast pair cosines a=T.I, b=T.P, c=I.P; unit vectors expected.

    Clamp tiny negative roundoff and smooth sqrt at zero (epsilon1e-8).
    These are geometric scorer adaptations, not full published method losses.
    """
    if scorer == 'cosine_sum': return a+b+c
    if scorer == 'gram_volume':
        square = 1+2*a*b*c-a.square()-b.square()-c.square()
    elif scorer == 'triangle_area':
        square = ((2-2*a)*(2-2*b)-(1-a-b+c).square())/4
    else: raise ValueError(f'Unknown geometric scorer: {scorer}')
    return -(square.clamp_min(0)+1e-8).sqrt()


def geometric_classification_logits(text, image, point, scorer, scale=1.):
    if image.shape != point.shape or text.ndim != 2 or image.ndim != 2 or text.shape[1] != image.shape[1]:
        raise ValueError('Need class text [C,D] and paired image/point [N,D]')
    return scale*geometric_score(image@text.T, point@text.T, (image*point).sum(-1)[:,None], scorer)


def geometric_point_scores(text, image, candidates, scorer):
    """Paired (T,I) queries versus candidate points, [Q,K], no QxQxK cube."""
    if text.shape != image.shape: raise ValueError('Paired queries must have equal shapes')
    return geometric_score((text*image).sum(-1)[:,None],text@candidates.T,image@candidates.T,scorer)


def gradient_probe(t, i, p, scale, scorer='cosine_sum'):
    """Embedding-gradient diagnostic under FULL negatives, not parameter gradients.

    Decompose dL into the positive numerator, partial-negative denominator,
    and fully mismatched denominator contributions, averaging all anchors.
    """
    vectors=[v.detach().double().requires_grad_(True) for v in (t,i,p)]
    raw=score_cube(*vectors,scorer)*float(scale)
    n=len(t);ids=torch.arange(n,device=t.device);masks=candidate_masks(n,t.device)
    positive=-raw[ids,ids,ids].mean()
    masses=torch.zeros_like(raw)
    for anchor in range(3):
        prob=raw.movedim(anchor,0).reshape(n,-1).softmax(-1).reshape(n,n,n).movedim(0,anchor)
        masses+=prob.detach()/(3*n)
    components={'positive_numerator':positive,
                'positive_denominator':(raw*masses*masks['positive']).sum(),
                'partial_denominator':(raw*masses*masks['partial']).sum(),
                'mismatch_denominator':(raw*masses*masks['mismatch']).sum()}
    gradients={name:torch.cat([g.flatten() for g in torch.autograd.grad(value,vectors,retain_graph=True)])
               for name,value in components.items()}
    ref=gradients['positive_numerator']
    result={name:{'norm':float(g.norm()),'cosine_with_positive_numerator':float(F.cosine_similarity(g,ref,dim=0))}
            for name,g in gradients.items()}
    result['note']='Gradients w.r.t. embeddings on a fixed evaluation subset, not shared encoder parameter gradients; no proof of harm.'
    result['n']=n
    return result


# Both public spellings select the same implementation.
sampled_mask_indices = sampled_rowcol_indices
sampled_mask_loss = sampled_rowcol_loss
chunked_mask_loss = chunked_rowcol_loss
