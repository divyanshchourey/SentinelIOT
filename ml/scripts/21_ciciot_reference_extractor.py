from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FLAGS = dict(fin='fin', syn='syn', rst='reset', psh='push', ack='ack', ece='ece', cwr='cwr')
PROTOS = ['HTTP','HTTPS','DNS','Telnet','SMTP','SSH','IRC','TCP','UDP','DHCP','ARP','ICMP','IGMP','IPv','LLC']

def extract(path, window, features):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ['frame.time_epoch','frame.len','frame.cap_len','eth.type','ip.proto','ip.ttl','tcp.hdr_len','tcp.srcport','tcp.dstport','udp.srcport','udp.dstport','frame.protocols'] + ['tcp.flags.'+v for v in FLAGS.values()]
    missing = set(required)-set(raw.columns)
    if missing: raise ValueError(f'Missing capture fields: {sorted(missing)}')
    rows=[]; last=None; skipped=0
    for r in raw.to_dict('records'):
        ts=float(r['frame.time_epoch']); size=int(r['frame.cap_len'])
        if not np.isfinite(ts) or size<=0 or size!=int(r['frame.len']):
            raise ValueError('Invalid or truncated frame; recapture with full snap length')
        et=int(r['eth.type'],16) if r['eth.type'] else -1
        if et not in (0x800,0x806):
            skipped+=1; continue
        iat=0.0 if last is None else ts-last
        last=ts
        d={k:0 for k in features}; d.update(ts=ts, IAT=iat)
        d['Tot size']=size
        if et==0x806: d['ARP']=1
        else:
            d['IPv']=d['LLC']=1
            d['Protocol Type']=int(r['ip.proto']); d['Time_To_Live']=int(r['ip.ttl'])
            tokens=r['frame.protocols'].split(':')
            p=d['Protocol Type']; d['ICMP']=int(p==1); d['IGMP']=int(p==2)
            if p==6 and 'tcp' in tokens:
                d['TCP']=1; d['Header_Length']=int(r['tcp.hdr_len'])
                ports={int(r['tcp.srcport']),int(r['tcp.dstport'])}
                for name,port in [('HTTP',80),('HTTPS',443),('Telnet',23),('SMTP',25),('SSH',22),('IRC',21)]: d[name]=int(port in ports)
                for name,field in FLAGS.items():
                    v=r['tcp.flags.'+field].lower()
                    if v not in ('0','1','true','false','0x0000','0x0001'): raise ValueError(f'Unknown TCP flag: {v}')
                    d[name+'_flag_number']=int(v in ('1','true','0x0001'))
                for name in ('ack','syn','fin','rst'): d[name+'_count']=d[name+'_flag_number']
            elif p==17 and 'udp' in tokens:
                d['UDP']=1; d['Header_Length']=8
                ports={int(r['udp.srcport']),int(r['udp.dstport'])}
                d['DNS']=int(53 in ports); d['DHCP']=int(ports=={67,68})
        rows.append(d)
    packets=pd.DataFrame(rows)
    out=[]; rejected=0
    for start in range(0,len(packets)-window+1,window):
        g=packets.iloc[start:start+window]; duration=g.ts.max()-g.ts.min()
        if duration<=0: rejected+=1; continue
        d=g[features].mean().to_dict(); sizes=g['Tot size']
        d['Protocol Type']=g['Protocol Type'].mode().iloc[0]
        for name in ('ack','syn','fin','rst'): d[name+'_count']=g[name+'_count'].sum()
        d.update({'Rate':window/duration,'Tot sum':sizes.sum(),'Min':sizes.min(),'Max':sizes.max(),'AVG':sizes.mean(),'Std':sizes.std(ddof=1),'Variance':sizes.var(ddof=1)})
        out.append(d)
    result=pd.DataFrame(out,columns=features)
    if result.empty: raise ValueError('No complete valid windows; capture more packets')
    if not np.isfinite(result.to_numpy(dtype=float)).all(): raise ValueError('Nonfinite output')
    output=path.parent/f'reference_candidate_{window}_{path.stem}.csv'
    result.to_csv(output,index=False)
    print(f'Accepted packets: {len(rows)}; excluded non-IPv4/ARP: {skipped}; incomplete tail: {len(rows)%window}; zero-duration windows: {rejected}')
    print(f'Rows: {len(result)}; features: {len(features)}; output: {output}')
    print('Experimental reference candidate only; parity and model suitability NOT verified.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--window',type=int,choices=[10,100],default=10); a=p.parse_args()
    features=json.loads((ROOT/'ml/artifacts/candidate_feature_schema.json').read_text(encoding='utf-8'))['candidate_features']
    if len(features)!=38 or len(set(features))!=38: raise ValueError('Invalid schema')
    extract(a.input,a.window,features)
