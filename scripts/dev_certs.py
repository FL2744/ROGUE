#!/usr/bin/env python3
"""Private local test CA; production requires independently protected CA/keys."""
import argparse,ipaddress,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',default='certs');p.add_argument('--dns',default='localhost');a=p.parse_args();d=Path(a.output);d.mkdir(mode=0o700,parents=True,exist_ok=False)
def run(*args):subprocess.run(['openssl',*args],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
run('req','-x509','-newkey','rsa:3072','-nodes','-keyout',str(d/'ca.key'),'-out',str(d/'ca.crt'),'-days','30','-subj','/CN=ROGUE Development CA','-addext','basicConstraints=critical,CA:TRUE','-addext','keyUsage=critical,keyCertSign,cRLSign','-addext','subjectKeyIdentifier=hash')
for name in ['context','decoder','client','worker-0','worker-1','worker-2','worker-3','unauthorized']:
    ext=d/(name+'.ext');ext.write_text('basicConstraints=critical,CA:FALSE\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth,clientAuth\nsubjectAltName=DNS:localhost,DNS:'+a.dns+',IP:127.0.0.1\n')
    run('req','-newkey','rsa:2048','-nodes','-keyout',str(d/(name+'.key')),'-out',str(d/(name+'.csr')),'-subj','/CN='+name)
    run('x509','-req','-in',str(d/(name+'.csr')),'-CA',str(d/'ca.crt'),'-CAkey',str(d/'ca.key'),'-CAcreateserial','-out',str(d/(name+'.crt')),'-days','7','-extfile',str(ext))
for key in d.glob('*.key'):key.chmod(0o600)
print(d)
