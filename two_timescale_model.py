#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
two_timescale_model.py  (model version v3)
==========================================

Minimal two-timescale model for

    "What Predictive Brains Inherit: An Evolutionary Account of Cognition"
    Leonel Gomez-Sena
    Seccion Neurociencias, Facultad de Ciencias, Universidad de la Republica

This is the script that produced every quantitative result reported in the
Supplementary Material (Sections S1-S2, Table S1, Figures S1-S2) and in the
"A minimal two-timescale demonstration" subsection of the main text.

Running it reproduces those numbers exactly. All randomness derives from
explicit seeds; there is no hidden state and no dependence on execution order.

--------------------------------------------------------------------------
PROVENANCE
--------------------------------------------------------------------------
The numerical core of this file is unchanged from the version used to
generate the published results. The only modifications are input/output
conveniences, which cannot affect any reported quantity:

  1. The output directory is now a command-line argument defaulting to the
     current working directory, instead of a hard-coded absolute path.
  2. Figures are written as the two composite panels referenced by the
     manuscript (Figure S1 = panels A and B; Figure S2 = panels C and D)
     rather than as four separate files.
  3. This docstring was added.

--------------------------------------------------------------------------
TWO DISTINCT THRESHOLDS -- please note
--------------------------------------------------------------------------
The study uses two different thresholds, for two different purposes:

  * COMPETENCE CRITERION (Sections S2, used in Experiments B, C and D):
        MSE <= sigma_noise^2 + (1 - rho) d sigma_task^2,  rho = 0.70
        = 1.266, equivalently fitness >= -1.266.
    This fixes the level of competence a system must reach, defined before
    the runs as removal of 70% of task-specific variance.

  * WITHIN-LIFE THRESHOLD (used only in Experiment A):
        MSE <= 2 sigma_noise^2 = 0.18
    This is twice the irreducible observation noise. It marks the point at
    which a single learning trajectory has essentially converged on its
    task, and is what "time to the within-life criterion" refers to.

They are not the same number and are not interchangeable.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
    python two_timescale_model.py [--outdir DIR]

Writes to DIR (default "."):
    proof_of_concept_priors_v3_results.json
    figureS1_encapsulation_functional_bundle.png
    figureS2_selective_cost_multiple_implementations.png

Requires numpy; matplotlib for the figures. Runs in about one minute.
"""

from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class Config:
    d: int = 8
    sigma_task: float = 0.7
    obs_noise: float = 0.3
    lifetime: int = 40
    tasks_per_life: int = 2
    pop: int = 30
    generations: int = 50
    elite_frac: float = 0.30
    mut_sigma: float = 0.15
    seed: int = 0
    lr_grid: tuple = (0.0025,0.005,0.01,0.02,0.05,0.1,0.2,0.4)
    explained_task_variance: float = 0.70
    validation_lives: int = 8
    selection_batches: int = 2
    @property
    def irreducible_mse(self): return self.obs_noise**2
    @property
    def static_optimal_prior_mse(self): return self.obs_noise**2 + self.d*self.sigma_task**2
    @property
    def competence_mse(self):
        return self.obs_noise**2 + (1.0-self.explained_task_variance)*self.d*self.sigma_task**2
    @property
    def competence_fitness(self): return -self.competence_mse

def make_world(cfg, seed): return np.random.default_rng(seed).normal(0,1,cfg.d)
def sample_task(cfg, mu_star, rng): return rng.normal(mu_star,cfg.sigma_task)
def update_theta(theta, err, x, lr, rule):
    if rule=='sgd': return theta - lr*err*x
    if rule=='nlms': return theta - lr*err*x/(1e-8 + float(x@x))
    raise ValueError(rule)

def live(cfg, genome, mu_star, task_seed, *, plastic=True, use_prior=True, lr_override=None, update_rule='sgd'):
    rng=np.random.default_rng(int(task_seed))
    theta0=genome['m'] if use_prior else np.zeros(cfg.d)
    lr=float(np.exp(genome['log_lr']) if lr_override is None else lr_override)
    errs=[]
    for _ in range(cfg.tasks_per_life):
        w=sample_task(cfg,mu_star,rng); theta=theta0.copy()
        for _t in range(cfg.lifetime):
            x=rng.normal(0,1,cfg.d); y=float(w@x+rng.normal(0,cfg.obs_noise))
            err=float(theta@x-y); errs.append(err*err)
            if plastic: theta=update_theta(theta,err,x,lr,update_rule)
    e=np.asarray(errs); return -float(e.mean()), e

def rewards_over_seeds(cfg,genome,mu_star,seeds,*,plastic,use_prior,lr_override=None,update_rule='sgd'):
    return np.asarray([live(cfg,genome,mu_star,int(s),plastic=plastic,use_prior=use_prior,lr_override=lr_override,update_rule=update_rule)[0] for s in seeds])

def best_lr_for(cfg,genome,mu_star,tune_seeds,*,plastic,use_prior,update_rule='sgd'):
    if not plastic: return None
    vals=[rewards_over_seeds(cfg,genome,mu_star,tune_seeds,plastic=plastic,use_prior=use_prior,lr_override=lr,update_rule=update_rule).mean() for lr in cfg.lr_grid]
    return cfg.lr_grid[int(np.argmax(vals))]

def init_genome(cfg,rng): return {'m':rng.normal(0,0.1,cfg.d),'log_lr':float(np.log(0.05))}
def mutate(cfg,g,rng): return {'m':g['m']+rng.normal(0,cfg.mut_sigma,cfg.d),'log_lr':float(g['log_lr']+rng.normal(0,cfg.mut_sigma))}
def copy_genome(g): return {'m':g['m'].copy(),'log_lr':float(g['log_lr'])}

def evolve(cfg,mu_star,*,seed,plastic=True,use_prior=True,update_rule='sgd',validation_seeds=None):
    rng=np.random.default_rng(seed)
    if validation_seeds is None: validation_seeds=np.arange(900000,900000+cfg.validation_lives)
    pop=[init_genome(cfg,rng) for _ in range(cfg.pop)]
    n_elite=max(1,int(cfg.elite_frac*cfg.pop))
    rows=[]; best_val=-np.inf; best_ever=None
    for gen in range(cfg.generations):
        batch=rng.integers(0,2**31-1,size=cfg.selection_batches)
        fits=np.asarray([rewards_over_seeds(cfg,g,mu_star,batch,plastic=plastic,use_prior=use_prior,update_rule=update_rule).mean() for g in pop])
        order=np.argsort(fits)[::-1]; champion=pop[int(order[0])]
        val_fit=float(rewards_over_seeds(cfg,champion,mu_star,validation_seeds,plastic=plastic,use_prior=use_prior,update_rule=update_rule).mean())
        dist=float(np.linalg.norm(champion['m']-mu_star)) if use_prior else float('nan')
        rows.append((gen,float(fits[order[0]]),val_fit,dist))
        if val_fit>best_val: best_val=val_fit; best_ever=copy_genome(champion)
        elite=[pop[int(i)] for i in order[:n_elite]]
        newpop=[copy_genome(g) for g in elite]
        while len(newpop)<cfg.pop: newpop.append(mutate(cfg,elite[int(rng.integers(n_elite))],rng))
        pop=newpop
    return best_ever,np.asarray(rows,float)

def time_to_competence(errors,threshold,window=5):
    mov=np.convolve(errors,np.ones(window)/window,mode='valid')
    idx=np.flatnonzero(mov<=threshold)
    return int(idx[0]+window) if len(idx) else len(errors)

def bootstrap_ci(x,seed=123,n=4000):
    x=np.asarray(x,float); rng=np.random.default_rng(seed)
    boots=np.mean(rng.choice(x,size=(n,len(x)),replace=True),axis=1)
    return tuple(np.quantile(boots,[0.025,0.975]))

def experiment_A(cfg,mu):
    val=np.arange(100000,100000+cfg.validation_lives)
    best,hist=evolve(cfg,mu,seed=cfg.seed,plastic=True,use_prior=True,validation_seeds=val)
    tune=np.arange(110000,110040); ev=np.arange(120000,120300)
    lr_prior=best_lr_for(cfg,best,mu,tune,plastic=True,use_prior=True)
    lr_flat=best_lr_for(cfg,best,mu,tune,plastic=True,use_prior=False)
    tp=[];tf=[];threshold=2*cfg.irreducible_mse
    for s in ev:
        _,ep=live(cfg,best,mu,s,plastic=True,use_prior=True,lr_override=lr_prior)
        _,ef=live(cfg,best,mu,s,plastic=True,use_prior=False,lr_override=lr_flat)
        tp.append(time_to_competence(ep[:cfg.lifetime],threshold))
        tf.append(time_to_competence(ef[:cfg.lifetime],threshold))
    tp=np.asarray(tp);tf=np.asarray(tf);delta=tf-tp
    m=best['m'];cos=float(m@mu/(np.linalg.norm(m)*np.linalg.norm(mu)+1e-12))
    return best,hist,{'distance_initial':float(hist[0,3]),'distance_final':float(np.linalg.norm(m-mu)),'cosine':cos,
        'lr_prior':lr_prior,'lr_flat':lr_flat,'time_prior_mean':float(tp.mean()),'time_flat_mean':float(tf.mean()),
        'paired_advantage_mean':float(delta.mean()),'paired_advantage_ci95':bootstrap_ci(delta),
        'prior_faster_fraction':float(np.mean(delta>0))}

def experiment_B(cfg,mu,best):
    tune=np.arange(210000,210040); ev=np.arange(220000,220500)
    specs=[('prior+plasticity',True,True),('prior only',False,True),('plasticity only',True,False),('neither',False,False)]
    out={}
    for name,plastic,use_prior in specs:
        lr=best_lr_for(cfg,best,mu,tune,plastic=plastic,use_prior=use_prior)
        r=rewards_over_seeds(cfg,best,mu,ev,plastic=plastic,use_prior=use_prior,lr_override=lr)
        out[name]={'mean_fitness':float(r.mean()),'ci95':bootstrap_ci(r),'lr':lr,'passes_competence':bool(r.mean()>=cfg.competence_fitness)}
    return out

def first_crossing(hist,target):
    idx=np.flatnonzero(hist[:,2]>=target); return int(idx[0]) if len(idx) else None

def experiment_C(cfg,mu,n_reps=6):
    val=np.arange(310000,310000+cfg.validation_lives)
    hp=[];hn=[];cp=[];cn=[]
    for k in range(n_reps):
        _,p=evolve(cfg,mu,seed=3000+k,plastic=True,use_prior=True,validation_seeds=val)
        _,n=evolve(cfg,mu,seed=3000+k,plastic=False,use_prior=True,validation_seeds=val)
        hp.append(p);hn.append(n);cp.append(first_crossing(p,cfg.competence_fitness));cn.append(first_crossing(n,cfg.competence_fitness))
    return {'hist_plastic':np.stack(hp),'hist_no_plastic':np.stack(hn),'cross_plastic':cp,'cross_no_plastic':cn}

def experiment_D(cfg,mu,n_seeds=4):
    val=np.arange(410000,410000+cfg.validation_lives); records=[]
    for rule in ('sgd','nlms'):
        for k in range(n_seeds):
            best,h=evolve(cfg,mu,seed=4000+100*(rule=='nlms')+k,plastic=True,use_prior=True,update_rule=rule,validation_seeds=val)
            f=float(rewards_over_seeds(cfg,best,mu,val,plastic=True,use_prior=True,update_rule=rule).mean())
            records.append({'rule':rule,'seed':k,'fitness':f,'lr':float(np.exp(best['log_lr']))})
    summary={}
    for rule in ('sgd','nlms'):
        rr=[r for r in records if r['rule']==rule]
        summary[rule]={'mean_fitness':float(np.mean([r['fitness'] for r in rr])),'sd_fitness':float(np.std([r['fitness'] for r in rr]))}
    return records,summary

# ==========================================================================
# FIGURES
# ==========================================================================

def plot_panels(cfg, histA, bgrid, cres, drecords, outdir):
    """
    Figure S1 = panels A and B; Figure S2 = panels C and D, matching the
    figure numbering used in the Supplementary Material.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    paths = {}
    crit = cfg.competence_fitness
    names = ['prior+plasticity', 'plasticity only', 'prior only', 'neither']

    # ---- Figure S1 -------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    ax[0].plot(histA[:, 0], histA[:, 3], color='tab:blue')
    ax[0].set_xlabel('Generation')
    ax[0].set_ylabel(r'$\|m-\mu^*\|$')
    ax[0].set_title('A   The inherited prior approaches environmental structure')
    ax[0].grid(alpha=0.3)

    means = [bgrid[n]['mean_fitness'] for n in names]
    errs = [[means[i] - bgrid[names[i]]['ci95'][0] for i in range(4)],
            [bgrid[names[i]]['ci95'][1] - means[i] for i in range(4)]]
    ax[1].bar(range(4), means, yerr=errs, capsize=4,
              color=['tab:green', 'tab:blue', 'tab:orange', 'tab:gray'])
    ax[1].axhline(crit, color='black', linestyle='--', lw=1, label='competence criterion')
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels(names, rotation=18, ha='right', fontsize=8)
    ax[1].set_ylabel('Mean fitness')
    ax[1].set_title('B   Prior and plasticity as a functional bundle')
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis='y')

    fig.tight_layout()
    paths['S1'] = outdir / 'figureS1_encapsulation_functional_bundle.png'
    fig.savefig(paths['S1'], dpi=400, bbox_inches='tight')
    plt.close(fig)

    # ---- Figure S2 -------------------------------------------------------
    hp = cres['hist_plastic'][:, :, 2]
    hn = cres['hist_no_plastic'][:, :, 2]
    x = np.arange(cfg.generations)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for arr, label, colour in ((hp, 'with lifetime learning', 'tab:green'),
                               (hn, 'without lifetime learning', 'tab:gray')):
        mean = arr.mean(axis=0)
        sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
        ax[0].errorbar(x, mean, yerr=sem, label=label, errorevery=5,
                       capsize=2, color=colour)
    ax[0].axhline(crit, color='black', linestyle='--', lw=1, label='competence criterion')
    ax[0].set_xlabel('Generation')
    ax[0].set_ylabel('Validation fitness')
    ax[0].set_title('C   Selective evaluations to competence')
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    for i, (rule, name, colour) in enumerate((('sgd', 'SGD', 'tab:blue'),
                                              ('nlms', 'normalized LMS', 'tab:red'))):
        vals = [r['fitness'] for r in drecords if r['rule'] == rule]
        ax[1].scatter(np.full(len(vals), i), vals, color=colour, zorder=3)
        ax[1].plot([i - .18, i + .18], [np.mean(vals)] * 2, color=colour, lw=2, zorder=4)
    ax[1].axhline(crit, color='black', linestyle='--', lw=1, label='competence criterion')
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(['SGD', 'normalized LMS'])
    ax[1].set_ylabel('Validation fitness')
    ax[1].set_title('D   Distinct rules meet a common demand')
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis='y')

    fig.tight_layout()
    paths['S2'] = outdir / 'figureS2_selective_cost_multiple_implementations.png'
    fig.savefig(paths['S2'], dpi=400, bbox_inches='tight')
    plt.close(fig)

    return {k: str(v) for k, v in paths.items()}


# ==========================================================================
# MAIN
# ==========================================================================

def main(outdir='.'):
    cfg = Config()
    mu = make_world(cfg, cfg.seed)
    best, hA, a = experiment_A(cfg, mu)
    b = experiment_B(cfg, mu, best)
    c = experiment_C(cfg, mu)
    dr, ds = experiment_D(cfg, mu)
    for rule in ds:
        ds[rule]['passes_competence'] = bool(ds[rule]['mean_fitness'] >= cfg.competence_fitness)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    figures = plot_panels(cfg, hA, b, c, dr, outdir)

    serial_dr = [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                  for k, v in r.items()} for r in dr]
    cross = [x for x in c['cross_plastic'] if x is not None]
    result = {
        'model_version': 'v3',
        'config': asdict(cfg),
        'derived': {
            'inherited_parameters': cfg.d + 1,
            'irreducible_mse': cfg.irreducible_mse,
            'static_optimal_prior_mse': cfg.static_optimal_prior_mse,
            'competence_definition':
                f'{100*cfg.explained_task_variance:.0f}% reduction of task-specific variance',
            'competence_mse': cfg.competence_mse,
            'competence_fitness': cfg.competence_fitness,
            'within_life_threshold_mse': 2 * cfg.irreducible_mse},
        'A': a,
        'B': b,
        'C': {
            'cross_plastic': c['cross_plastic'],
            'cross_no_plastic': c['cross_no_plastic'],
            'median_generation_plastic': float(np.median(cross)) if cross else None,
            'selective_evaluations_at_median':
                int((np.median(cross) + 1) * cfg.pop) if cross else None,
            'target_fitness': cfg.competence_fitness,
            'target_mse': cfg.competence_mse},
        'D': {'records': serial_dr, 'summary': ds},
        'figures': figures}

    json_path = outdir / 'proof_of_concept_priors_v3_results.json'
    json_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Two-timescale model (v3) completed.')
    print(f"Competence criterion: MSE <= {cfg.competence_mse:.3f} "
          f"(fitness >= {cfg.competence_fitness:.3f}).")
    print(f"Within-life threshold (Experiment A only): "
          f"MSE <= {2*cfg.irreducible_mse:.3f}.")
    print(f"A: prior distance {a['distance_initial']:.3f} -> {a['distance_final']:.3f}, "
          f"cosine {a['cosine']:.3f}; paired advantage "
          f"{a['paired_advantage_mean']:.2f} steps, 95% CI "
          f"({a['paired_advantage_ci95'][0]:.2f}, {a['paired_advantage_ci95'][1]:.2f}).")
    print('B:', {k: (round(v['mean_fitness'], 3), v['passes_competence'])
                 for k, v in b.items()})
    print(f"C: crossings with learning {c['cross_plastic']}; "
          f"without learning {c['cross_no_plastic']}.")
    print('D:', {k: (round(v['mean_fitness'], 3), round(v['sd_fitness'], 3))
                 for k, v in ds.items()})
    print(f"\nOutput written to: {outdir.resolve()}")
    print(f"  {json_path.name}")
    for key in ('S1', 'S2'):
        print(f"  {Path(figures[key]).name}")
    return result


if __name__ == '__main__':
    import argparse

    # parse_known_args rather than parse_args: inside a notebook the kernel
    # passes its own arguments (-f /path/to/kernel-....json) on sys.argv, and
    # parse_args would abort on them. Unknown arguments are ignored here, so
    # this file runs unmodified from a notebook cell and from the command
    # line, and --outdir works in both.
    p = argparse.ArgumentParser(description='Reproduce the published results.')
    p.add_argument('--outdir', default='.',
                   help='directory for results.json and the two figures')
    args, _ = p.parse_known_args()
    main(args.outdir)
