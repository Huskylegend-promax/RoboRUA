"""Re-evaluate the wrist update on the 20 historical observations. No user code replay."""
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

from study import HERE, SAMPLE, bundle, save
from slide_vision import FEATURE, select_slide, slide_error
from evolution.mining_vision import frame_data, locate


def observed(e):
    with closing(sqlite3.connect(Path(SAMPLE['database']).as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        query = "SELECT started,ended,meta FROM episodes WHERE id=? AND json_extract(meta,'$.batch_id')=?"
        start, end, raw = db.execute(query, (e['id'], SAMPLE['batch_id'])).fetchone()
        meta = json.loads(raw)
        if (start != e['started'] or end != e['ended']
                or any(e[key] != meta.get(key) for key in ('task','robot','seed','layout_sha256','experiment_id'))):
            raise ValueError('历史记录有变更')
        moves = []
        for q, payload in db.execute("SELECT seq,data FROM events WHERE episode=? AND kind='actions' ORDER BY seq",
                                     (e['id'],)):
            item = json.loads(payload)
            if item.get('parent') is None and item['name'] in ('goto','gripper') and not item['kwargs'].get('dry_run'):
                moves.append(dict(item,seq=q))
    return meta['initial_observation'], moves


def evaluate(e):
    first, moves = observed(e)
    params, detail = select_slide(first)
    coarse = detail['coarse']
    wrist = frame_data(moves[0]['after']['cameras']['wrist'])
    fine, _, spacing = locate(wrist, FEATURE, coarse)
    before_grip = moves[2]['before']['arms']['arm']['xyz']

    def gap(point):
        guess = [x + dx for x,dx in zip(point[:2],params['grasp_offset'][:2])]
        return 1000 * math.dist(guess,before_grip[:2])

    return dict(episode=e['id'], layout=e['layout_sha256'], seed=e['seed'],
                span=[moves[0]['seq'],moves[-1]['seq']+1],
                direct=len(moves)==6, coarse_mm=gap(coarse), wrist_mm=gap(fine),
                shift_mm=1000*math.dist(fine, coarse), mm_per_px=spacing,
                closing_angle_deg=abs((moves[1]['kwargs']['yaw'] - params['yaw']+90)%180-90),
                **slide_error(moves[-1]['after'],detail))


if __name__ == '__main__':
    ids = set(bundle('slide')['sources'])
    results = [evaluate(e) for e in SAMPLE['episodes'] if e['id'] in ids]
    if len(results) != len(ids):
        raise ValueError('记录数不符')
    summary = {k:dict(median=median(r[k] for r in results), maximum=max(r[k] for r in results))
               for k in ('coarse_mm','wrist_mm','shift_mm','mm_per_px','closing_angle_deg','xy_mm','yaw_deg')}
    print(len(results), 'episodes',len(Counter(r['layout'] for r in results)), 'layouts',summary)
    save(HERE/'historical_slide.json', dict(summary=summary,rows=results))
