#!/usr/bin/env python3
"""Generate Slurm scripts without embedding unchecked scheduler directives."""
import argparse,re,shlex
p=argparse.ArgumentParser();p.add_argument('--account',required=True);p.add_argument('--partition',default='a100_normal_q');p.add_argument('--root',required=True);p.add_argument('--time',default='04:00:00');p.add_argument('--cpus',type=int,default=8);p.add_argument('--memory',type=int,default=64);p.add_argument('--module',default='');p.add_argument('--output',required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
for value in (a.account,a.partition):
 if not re.fullmatch(r'[A-Za-z0-9_-]+',value):p.error('invalid Slurm account/partition')
if not re.fullmatch(r'\d{1,3}:\d{2}:\d{2}',a.time):p.error('use HH:MM:SS')
if not a.root.startswith('/') or not 1<=a.cpus<=128 or not 1<=a.memory<=2048:p.error('invalid path/resources')
if a.module and not re.fullmatch(r'[A-Za-z0-9_./+-]+',a.module):p.error('invalid module')
cmd=a.command[1:] if a.command[:1]==['--'] else a.command
if not cmd:p.error('provide a command after --')
s=f'''#!/bin/bash
#SBATCH --job-name=rogue
#SBATCH --account={a.account}
#SBATCH --partition={a.partition}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task={a.cpus}
#SBATCH --mem={a.memory}G
#SBATCH --time={a.time}
#SBATCH --signal=USR1@120
#SBATCH --output=rogue-%j.out
set -euo pipefail
'''
if a.module:s+='module load '+shlex.quote(a.module)+'\n'
s+='cd '+shlex.quote(a.root+'/source')+'\n'
s+='export HF_HOME='+shlex.quote(a.root+'/cache/huggingface')+'\n'
s+='export OMP_NUM_THREADS='+str(a.cpus)+'\n'
s+='srun '+shlex.join([a.root+'/venv/bin/python','-m','rogue.cli',*cmd])+'\n'
open(a.output,'w').write(s);print(a.output)
