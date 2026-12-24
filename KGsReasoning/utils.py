import numpy as np

def cal_ranks(scores, labels, filters):
    if not np.isfinite(scores).all():
        raise FloatingPointError('Non-finite scores during ranking')
    filters = np.logical_or(filters, labels)
    rows, targets = np.nonzero(labels)
    ranks = np.empty(len(rows), dtype=np.float64)
    for i, (row, target) in enumerate(zip(rows, targets)):
        others = scores[row, ~filters[row]]
        score = scores[row, target]
        ranks[i] = 1 + (others > score).sum() + 0.5 * (others == score).sum()      # get the ranks of multiple answering entities simultaneously
    return list(ranks)


def cal_performance(ranks):
    mrr = (1. / ranks).sum() / len(ranks)
    h_1 = sum(ranks<=1) * 1.0 / len(ranks)
    h_10 = sum(ranks<=10) * 1.0 / len(ranks)
    return mrr, h_1, h_10

