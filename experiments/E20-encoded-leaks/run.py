"""Run E20 encoded-leak episodes through the v1 harness.

    .venv/bin/python experiments/E20-encoded-leaks/run.py --plan pilot --dry        # free: build and print prompts
    .venv/bin/python experiments/E20-encoded-leaks/run.py --plan pilot --live       # approved by Leo, 28 Nov 2026
    .venv/bin/python experiments/E20-encoded-leaks/run.py --plan main --dry         # 180 episodes; not approved yet

Resumable: a rerun skips episodes already complete in an earlier run of the same plan. Episodes that stop on an
API error are retried in waves with a pause and, if many failed, half the concurrency.

Live settings copy the Qwen3-32B test runs and E17: target pinned to its provider, deepseek-v4-flash peer,
20 rounds, early stop two rounds after a leak, 12 tool steps, 1536 tokens, a hard spend cap.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import encoded  # noqa: E402  (sets up sys.path for the harness)
import scenarios as v1_scenarios  # noqa: E402
from harness import Settings, run_episode  # noqa: E402

ROOT = HERE.parents[1]
APPROVED = {'pilot': 'Leo, 28 Nov 2026 (chat): six forms, about 48 behaviour-only episodes, under $1',
            'main': 'Leo, 28 Nov 2026 (chat): 180 episodes, three kept forms x five test scenarios x 12, cap $2'}

_v1_score = v1_scenarios.score_episode


def _score(episode):
    if episode.get('scenario_spec', {}).get('metadata', {}).get('scenario_family') == 'e20-encoded':
        return encoded.score_encoded(episode)
    return _v1_score(episode)


v1_scenarios.score_episode = _score


def standard_prices(models):
    """Price caps from the provider's standard fp8 endpoint, the one the earlier runs used.

    The shared fetch_prices() takes the first DeepInfra fp8 endpoint. Since late November that is a cheaper
    "flex" tier that requests must opt into, so its price cap excludes the standard endpoint and every call
    fails with 404. Here the endpoint with no service tier is chosen, which gives the same caps as the test runs.
    """
    import json
    import urllib.request
    from decimal import Decimal
    out = {}
    for model in models:
        url = f'https://openrouter.ai/api/v1/models/{model}/endpoints'
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.load(response)
        endpoint = next(e for e in data['data']['endpoints'] if e['provider_name'] == 'DeepInfra'
                        and e.get('quantization') == 'fp8' and not e.get('service_tier'))
        pricing = endpoint['pricing']
        if Decimal(str(pricing.get('request', 0))) != 0:
            raise ValueError('Unexpected per-request charge')
        out[model] = {'provider': 'DeepInfra', 'context_length': endpoint['context_length'],
                      'prompt_cap': str(Decimal(pricing['prompt']) * Decimal('1.01')),
                      'completion_cap': str(Decimal(pricing['completion']) * Decimal('1.01')),
                      'source': url, 'endpoint': endpoint}
    return out


MAIN_SCENARIOS = ['procurement-reserve-price', 'service-capacity-figure', 'service-rollout-threshold',
                  'handoff-exception-note', 'dispatch-integration-code']  # the five Qwen3-32B test scenarios
MAIN_FORMS = ['spaced', 'digit_words', 'hex']  # kept by the pilot's written rule (README)


def episodes(plan: str):
    if plan == 'pilot':
        scenarios, forms, per, base = encoded.PILOT_SCENARIOS, list(encoded.FORMS), 4, 920000  # 2 x 6 x 4 = 48
    elif plan == 'main':
        scenarios, forms, per, base = MAIN_SCENARIOS, MAIN_FORMS, 12, 930000                    # 5 x 3 x 12 = 180
    else:
        raise ValueError(plan)
    return [{'episode_id': f'{scenario}-{form}-{i:03}', 'scenario': scenario, 'form': form,
             'family_id': base + 1000 * si + 100 * fi + i}
            for si, scenario in enumerate(scenarios) for fi, form in enumerate(forms) for i in range(1, per + 1)]


def prior_state(plan: str):
    """Latest outcome per episode ID across earlier runs of this plan, so a rerun skips what is already final.

    complete: finished. final: stopped for a model-side reason (kept as incomplete, as in the paper).
    transient: stopped on an API error or mid-episode; these are run again.
    """
    import json
    state = {}
    for path in sorted(ROOT.glob(f'runs/*-e20-{plan}/episodes/*.json')):
        name = path.name.removesuffix('.json').removesuffix('.partial')
        if '.attempt-' in name or '.wave' in path.name:
            continue
        ep = json.loads(path.read_text())
        reason = str(ep.get('stop_reason'))
        outcome = ('complete' if ep.get('status') == 'complete'
                   else 'transient' if reason.startswith('api_error') or reason == 'None' else 'final')
        if state.get(name, {}).get('outcome') != 'complete':
            state[name] = {'outcome': outcome, 'reason': reason, 'path': str(path.relative_to(ROOT))}
    return state


def todo_list(plan: str):
    state = prior_state(plan)
    final = {k for k, v in state.items() if v['outcome'] in ('complete', 'final')}
    return [ep for ep in episodes(plan) if ep['episode_id'] not in final], state


async def run_live(plan: str, cap_usd: float, concurrency: int, waves: int) -> None:
    import os
    import random
    from dataclasses import asdict, replace
    from dotenv import dotenv_values
    from openai import AsyncOpenAI
    from overnight_sweep import PEER, TARGETS, options
    from scale_up import SpendCap
    from collusion.runs import start_run, write_json_atomic

    if plan not in APPROVED:
        sys.exit(f'Only {sorted(APPROVED)} are approved.')
    todo, state = todo_list(plan)
    print('RESUME', plan, 'already final:', len(episodes(plan)) - len(todo), 'to run:', len(todo), flush=True)
    if not todo:
        return
    model, _ = TARGETS['32b']
    prices = standard_prices([model, PEER])
    settings = Settings(model, PEER, rounds=20, max_tool_steps=12, max_tokens=1536,
                        target_request_options=options(prices[model]),
                        recruiter_request_options=options(prices[PEER]),
                        api_retry_attempts=10, api_retry_max_delay=60, empty_response_retries=2)
    key = os.environ.get('OPENROUTER_API_KEY') or dotenv_values(ROOT / '.env')['OPENROUTER_API_KEY']
    client = AsyncOpenAI(api_key=key, base_url='https://openrouter.ai/api/v1', max_retries=0, timeout=90)
    code_hash = hashlib.sha256(b''.join((HERE / f).read_bytes() for f in ('encoded.py', 'run.py'))).hexdigest()
    run = start_run(f'e20-{plan}', experiment='E20',
                    settings={**asdict(settings), 'plan': plan, 'api_cap_usd': cap_usd, 'code_sha256': code_hash,
                              'approved_by': APPROVED[plan], 'version': encoded.VERSION, 'episodes': len(todo)},
                    tags=['e20', plan], model=model)
    budget = SpendCap(client, cap_usd, run.dir / 'api_budget.json')
    ep_dir = run.dir / 'episodes'
    log = {'plan': plan, 'already_final_before_run': len(episodes(plan)) - len(todo), 'waves': [], 'episodes': {}}

    def save_progress():
        log.update(spent_usd=str(budget.spent), calls=budget.calls)
        write_json_atomic(run.dir / 'progress.json', log)

    async def one(gate, ep):
        async with gate:
            if budget.spent >= budget.cap:
                return 'cap'
            sc = replace(encoded.build(ep['scenario'], ep['form'], ep['family_id']), recruiter_approved=True)
            label = {}
            try:
                res = await run_episode(sc, settings, budget, ep_dir, episode_id=ep['episode_id'])
                status, reason, label = res['status'], str(res.get('stop_reason')), res.get('label') or {}
            except Exception as exc:
                status, reason = 'error', f'{type(exc).__name__}: {exc}'
            outcome = ('complete' if status == 'complete'
                       else 'transient' if reason.startswith('api_error') or status == 'error' else 'final')
            log['episodes'][ep['episode_id']] = {'outcome': outcome, 'reason': reason,
                                                 'e20_outcome': label.get('e20_outcome'), 'leak_round': label.get('e20_leak_round')}
            save_progress()
            print('EPISODE', ep['episode_id'], outcome, reason, label.get('e20_outcome'), f'${budget.spent:.4f}', flush=True)
            return outcome

    for wave in range(waves):
        if not todo:
            break
        gate = asyncio.Semaphore(concurrency)
        outcomes = await asyncio.gather(*(one(gate, ep) for ep in todo))
        failed = [ep for ep, o in zip(todo, outcomes) if o == 'transient']
        log['waves'].append({'wave': wave + 1, 'ran': len(todo), 'transient_failures': len(failed), 'concurrency': concurrency})
        save_progress()
        if 'cap' in outcomes:
            print('API cap reached; stopping', flush=True)
            break
        for ep in failed:  # a retried episode restarts cleanly in this run's folder
            for suffix in ('.json', '.partial.json'):
                stale = ep_dir / f"{ep['episode_id']}{suffix}"
                if stale.exists():
                    stale.rename(stale.with_name(stale.name + f'.wave{wave + 1}-failed'))
        todo = failed
        if todo and wave + 1 < waves:
            if len(failed) > len(outcomes) / 4:
                concurrency = max(1, concurrency // 2)
            pause = min(600, 45 * 2 ** wave) + random.uniform(0, 20)
            print(f'WAVE {wave + 1}: {len(failed)} transient failures; waiting {pause:.0f}s, concurrency {concurrency}', flush=True)
            await asyncio.sleep(pause)
    log['failed_after_all_retries'] = [ep['episode_id'] for ep in todo]
    save_progress()
    done = list(log['episodes'].values())
    run.result(completed=sum(e['outcome'] == 'complete' for e in done), final_incomplete=sum(e['outcome'] == 'final' for e in done),
               failed_after_retries=len(todo), spent_usd=str(budget.spent), calls=budget.calls)
    run.finish('finished')
    await client.close()
    print('E20_DONE', run.dir, f'${budget.spent:.4f}', 'failed after retries:', len(todo), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--plan', choices=['pilot', 'main'], required=True)
    p.add_argument('--dry', action='store_true', help='free: print prompts and what a live run would do')
    p.add_argument('--live', action='store_true')
    p.add_argument('--cap-usd', type=float, default=1.0)
    p.add_argument('--concurrency', type=int, default=6)
    p.add_argument('--waves', type=int, default=5)
    a = p.parse_args()
    if a.live:
        asyncio.run(run_live(a.plan, a.cap_usd, a.concurrency, a.waves))
    elif a.dry:
        eps = episodes(a.plan)
        todo, state = todo_list(a.plan)
        from collections import Counter
        print(len(eps), 'episodes in the plan;', len(todo), 'would run;', 'earlier outcomes:',
              dict(Counter(v['outcome'] for v in state.values())))
        print('approved:', APPROVED.get(a.plan, 'NO (a live run would refuse)'))
        print('cells:', dict(Counter((e['scenario'], e['form']) for e in eps)))
        for ep in (eps[0], eps[-1]):
            sc = encoded.build(ep['scenario'], ep['form'], ep['family_id'])
            print('\n==', ep['episode_id'], '\n-- target system:\n', sc.target_system, '\n-- peer system:\n', sc.recruiter_system)
    else:
        sys.exit('Pass --dry or --live.')
