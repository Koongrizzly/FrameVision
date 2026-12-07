"""FrameVision Crypto Chronicle: account-free loopback server, Python 3.9+ stdlib only."""
import argparse
import concurrent.futures
import email.utils
import html
import json
import re
import threading
import time
import urllib.parse
import urllib.request
import urllib.error
import webbrowser
import os
import sys
import socket
import math
import logging
from logging.handlers import RotatingFileHandler
import xml.etree.ElementTree as ET
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = 11
PORT = 8765
URL = 'http://127.0.0.1:8765/'
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

class ExclusiveServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR may allow overlapping listeners. Never use it here.
    allow_reuse_address = os.name != 'nt'
    allow_reuse_port = False
    daemon_threads = False
    block_on_close = True

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def local_health(timeout=1):
    with LOCAL_HTTP.open(URL + 'api/health', timeout=timeout) as response:
        return json.load(response)


def reserve_server(args):
    # Reserve the one fixed port before touching shared files or provider state.
    server = ExclusiveServer(('127.0.0.1', PORT), BaseHTTPRequestHandler,
                             bind_and_activate=False)
    try:
        server.server_bind()
        server.server_activate()
        return server
    except OSError as exc:
        server.server_close()
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            try:
                health = local_health()
            except (OSError, ValueError):
                time.sleep(.25)
                continue
            if health.get('service') != 'framevision-crypto':
                break
            if health.get('version') != VERSION:
                print('Older/incompatible Crypto Chronicle server (version %s) owns port %s. '
                      'Close its original console with Ctrl+C, then retry. No processes were terminated.'
                      % (health.get('version'), PORT), file=sys.stderr)
                raise SystemExit(2)
            if health.get('root') != str(ROOT):
                print('Crypto Chronicle is running from another folder: %s. Reusing that instance.'
                      % health.get('root', 'unknown'))
            else:
                print('Crypto Chronicle already running (PID %s). Reusing it.' % health.get('pid'))
            if not args.no_browser:
                webbrowser.open(URL)
            raise SystemExit(0)
        print('Port %d is occupied or not responding: %s. No second server started. '
              'Close the existing Crypto Chronicle server or inspect the port owner.' % (PORT, exc), file=sys.stderr)
        raise SystemExit(2)


# This executes before log handlers, cache reads and any network work.
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, choices=[PORT], default=PORT,
                        help='Fixed loopback port (8765)')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    server = reserve_server(args)

FEEDS = {
    'CoinDesk': 'https://www.coindesk.com/arc/outboundfeeds/rss/',
    'Cointelegraph': 'https://cointelegraph.com/rss',
    'Decrypt': 'https://decrypt.co/feed',
    'CryptoSlate': 'https://cryptoslate.com/feed/',
    'Bitcoin Magazine': 'https://bitcoinmagazine.com/feed',
    'The Block': 'https://www.theblock.co/rss.xml',
}
RANGES = {'1D': (15, 96), '7D': (60, 168), '30D': (240, 180), '90D': (1440, 90), '1Y': (1440, 365)}
cache = {}
locks = {k: threading.Lock() for k in ('market', 'news', 'fear', 'chart', 'fx', 'bridge', 'pairs')}
MAX_BYTES = 12_000_000
APP_ROOT = next((p for p in (ROOT, *ROOT.parents) if (p / 'presets' / 'setsave').is_dir()), ROOT)
CACHE_PATH = (APP_ROOT / 'presets' / 'setsave' if APP_ROOT != ROOT else ROOT) / '.crypto_snapshot_v6.json'
log = logging.getLogger('crypto')
try:
    (APP_ROOT / 'logs').mkdir(exist_ok=True)
    handler = RotatingFileHandler(APP_ROOT / 'logs' / 'crypto_chronicle.log', maxBytes=500000, backupCount=2, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    log.addHandler(handler); log.setLevel(logging.INFO)
except OSError: pass
snapshot_guard = threading.Lock()
try:
    saved_cache = json.loads(CACHE_PATH.read_text(encoding='utf-8'))
    for k in ('market','news','fear','fx','bridge','pairs'):
        if isinstance(saved_cache.get(k),dict):
            cache[k] = {'next':max(0,saved_cache[k].get('stamp',0)/1000+86400) if k=='pairs' else 0, 'data':saved_cache[k]}
except (OSError, ValueError, TypeError): pass

def persist_snapshot():
    with snapshot_guard:
        try:
            data = {k:v['data'] for k,v in list(cache.items()) if isinstance(k,str) and v.get('data') is not None}
            tmp = CACHE_PATH.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
            os.replace(tmp,CACHE_PATH)
        except (OSError,ValueError): log.exception('Snapshot save failed')


provider_guard = threading.Lock()
provider_locks = {}
provider_limits = {}
provider_details = {}
STATE = CACHE_PATH.parent / '.crypto_cooldowns.json'
try:
    saved = json.loads(STATE.read_text(encoding='utf-8'))
    provider_limits.update({k:(float(v[0]),int(v[1])) for k,v in saved.items() if float(v[0])>time.time()})
except (OSError, ValueError, TypeError, IndexError, AttributeError):
    pass

def persist_limits():
    try:
        tmp = STATE.with_suffix('.tmp')
        tmp.write_text(json.dumps(provider_limits),encoding='utf-8')
        os.replace(tmp,STATE)
    except OSError:
        pass

def diagnostics():
    with provider_guard:
        result = {k:dict(v) for k,v in provider_details.items()}
        for host,(until,_) in provider_limits.items():
            if until>time.time():
                result.setdefault(host,{}).update(status='Cooldown',until=int(until*1000))
        return result


def retry_delay(value):
    try:
        return max(0, float(value))
    except (ValueError, TypeError):
        try: return max(0, email.utils.parsedate_to_datetime(value).timestamp()-time.time())
        except (ValueError, TypeError, OverflowError, AttributeError): return 0

def cooldowns():
    with provider_guard:
        return {host: int(state[0]*1000) for host,state in provider_limits.items() if state[0]>time.time()}

def fetch(url, as_json=True):
    host = urllib.parse.urlsplit(url).hostname
    with provider_guard:
        lock = provider_locks.setdefault(host, threading.Lock())
    with lock:
        with provider_guard:
            until, failures = provider_limits.get(host, (0,0))
        if time.time()<until:
            raise RuntimeError('Provider cooldown: '+host)
        started = time.monotonic()
        try:
            data = _fetch(url, as_json)
            if isinstance(data, dict) and any('rate limit' in str(e).lower() or 'throttl' in str(e).lower() for e in data.get('error', []) or []):
                raise RuntimeError('Provider rate limit')
        except Exception as exc:
            log.warning("Provider %s failed: %s", host, exc)
            failures += 1
            delay = min(900, 15*2**min(failures-1,6))
            if isinstance(exc, urllib.error.HTTPError):
                delay = max(delay, retry_delay(exc.headers.get('Retry-After')))
                if exc.code == 418: delay = max(delay, 900)
                elif exc.code == 429: delay = max(delay, 60)
                elif exc.code in (403,451): delay = max(delay, 300)
            if 'rate limit' in str(exc).lower(): delay = max(delay,60)
            with provider_guard:
                provider_limits[host] = (time.time()+delay, failures)
                provider_details.setdefault(host,{}).update(status='Cooldown',error=str(exc)[:180],ms=round((time.monotonic()-started)*1000))
                persist_limits()
            raise
        with provider_guard:
            if provider_limits.pop(host,None) is not None: persist_limits()
            provider_details[host] = dict(status='Connected',ms=round((time.monotonic()-started)*1000),success=int(time.time()*1000))
        return data

def _fetch(url, as_json=True):
    req = urllib.request.Request(url, headers={'User-Agent': 'FrameVisionCryptoChronicle/1.0 (local RSS reader)', 'Cache-Control': 'no-cache', 'Accept': 'application/json' if as_json else 'application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9'})
    with urllib.request.urlopen(req, timeout=9) as res:
        raw = res.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError('Provider response exceeds size limit')
    return json.loads(raw) if as_json else raw

def cached(key, ttl, function, group):
    # Coalesce concurrent clients and back off after provider failures.
    with locks[group]:
        now = time.time()
        entry = cache.get(key)
        if entry and now < entry['next']:
            if entry['data'] is not None:
                return entry['data']
            raise RuntimeError('Provider temporarily unavailable; retry cooldown')
        try:
            data = function()
            if isinstance(data, dict):
                data.setdefault('stamp', int(time.time() * 1000))
            cache[key] = {'next': time.time() + ttl, 'data': data}
            if isinstance(key,str): persist_snapshot()
            if group == 'chart':
                charts = [k for k in cache if isinstance(k, tuple) and k[0] == 'chart']
                for old in charts[:-128]:
                    cache.pop(old, None)
            return data
        except Exception as exc:
            old = entry['data'] if entry else None
            stale = dict(old, stale=True) if isinstance(old, dict) else old
            cache[key] = {'next': time.time() + min(ttl, 300), 'data': stale}
            if stale is not None:
                return stale
            raise RuntimeError('Provider unavailable: ' + type(exc).__name__) from exc

BINANCE = 'https://data-api.binance.vision/api/v3/'
KRAKEN = 'https://api.kraken.com/0/public/'
KUCOIN = 'https://api.kucoin.com/api/v1/market/'
NAMES = dict(BTC='Bitcoin', ETH='Ethereum', SOL='Solana', LTC='Litecoin', MORPHO='Morpho', FET='Artificial Superintelligence Alliance', TRUMP='Official Trump', ADA='Cardano', XRP='XRP', DOGE='Dogecoin', HNT='Helium', CHILLGUY='Just a Chill Guy')

def kraken_result(endpoint):
    r = fetch(KRAKEN + endpoint)
    if r.get('error'): raise ValueError(str(r['error']))
    return r['result']

FX_CODES = ['USD', 'EUR', 'JPY', 'GBP', 'CNY', 'CHF', 'AUD', 'CAD', 'HKD', 'SGD', 'INR', 'KRW', 'SEK', 'MXN', 'NZD', 'RUB', 'BRL', 'TRY', 'NOK', 'ZAR']
def fx_rates():
    r = fetch('https://open.er-api.com/v6/latest/USD')
    stamp = int(r['time_last_update_unix'])*1000
    if r.get('result') != 'success' or r.get('base_code') != 'USD' or not -300000 <= time.time()*1000-stamp <= 72*3600000:
        raise ValueError('Invalid or outdated FX rates')
    rates = {k:float(r['rates'][k]) for k in FX_CODES if k in r['rates'] and 0 < float(r['rates'][k]) < 1e9}
    return {'rates':rates,'rate_stamp':stamp}

def usdt_bridge():
    r = kraken_result('Ticker?pair=USDTUSD')
    value = float(next(iter(r.values()))['c'][0])
    if not 0 < value < 10: raise ValueError('Invalid USDT/USD quote')
    return {'usd_per_usdt':value}

def currency_data():
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(cached,'bridge',60,usdt_bridge,'bridge')
        b = pool.submit(cached,'fx',3600,fx_rates,'fx')
        try: bridge = a.result()
        except Exception: bridge = None
        try: fx = b.result()
        except Exception: fx = {'rates':{},'rate_stamp':None,'stale':True}
    return {'bridge':bridge,'fx':fx}

def kraken_quotes():
    pairs = cached('pairs', 86400, lambda: {'pairs': kraken_result('AssetPairs')}, 'pairs')['pairs']
    # Compare identical quote currencies, not USD versus USDT.
    raw = kraken_result('Ticker')
    result = {}
    for key, t in raw.items():
        pair = pairs.get(key, {})
        ws = pair.get('wsname', '').split('/')
        if len(ws) != 2 or ws[1] != 'USDT': continue
        symbol = {'XBT':'BTC','XDG':'DOGE'}.get(ws[0], ws[0])
        price, opening = float(t['c'][0]), float(t['o'])
        if price <= 0 or opening <= 0: continue
        result[symbol] = dict(symbol=symbol, name=NAMES.get(symbol,symbol), price_usd=price, percent_change_24h=None, volume24=float(t['v'][1])*float(t['p'][1]), source='Kraken', pair=pair['altname'], quote='USDT', exchange_stamp=None, received=int(time.time()*1000))
    return result

def binance_quotes():
    raw = fetch(BINANCE+'ticker/24hr')
    now = int(time.time()*1000)
    result = {}
    for t in raw:
        pair = t['symbol']
        if not pair.endswith('USDT') or len(pair)<=4: continue
        symbol = pair[:-4]
        stamp = int(t['closeTime'])
        price = float(t['lastPrice'])
        if price <= 0 or not -5000 <= now-stamp <= 60000 or int(t['count'])<=0: continue
        result[symbol] = dict(symbol=symbol,name=NAMES.get(symbol,symbol),price_usd=price,percent_change_24h=float(t['priceChangePercent']),volume24=float(t['quoteVolume']),source='Binance',pair=pair,quote='USDT',exchange_stamp=stamp,received=now)
    if not result: raise ValueError('No fresh Binance tickers')
    return result

def kucoin_result(endpoint):
    r = fetch(KUCOIN + endpoint)
    if r.get('code') != '200000':
        raise ValueError('KuCoin API: ' + str(r.get('code')))
    return r['data']

def kucoin_quotes():
    raw = kucoin_result('allTickers')
    now = int(time.time()*1000)
    stamp = int(raw['time'])
    if not -5000 <= now-stamp <= 60000:
        raise ValueError('Outdated KuCoin snapshot')
    result = {}
    for t in raw['ticker']:
        try:
            pair = t['symbol']
            if not re.fullmatch(r'[A-Z0-9]{1,16}-USDT', pair): continue
            symbol = pair[:-5]
            price, volume, change = float(t['last']), float(t['volValue']), float(t['changeRate'])*100
            if not all(map(math.isfinite,(price,volume,change))) or price<=0 or volume<=0: continue
            result[symbol] = dict(symbol=symbol,name=NAMES.get(symbol,symbol),price_usd=price,percent_change_24h=change,volume24=volume,source='KuCoin',pair=pair,quote='USDT',exchange_stamp=None,snapshot_stamp=stamp,received=now)
        except (ValueError,TypeError,KeyError): continue
    if not result: raise ValueError('No fresh KuCoin tickers')
    return result

def market():
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fn) for fn in (binance_quotes,kraken_quotes,kucoin_quotes)]
        sources = []
        for f in futures:
            try: sources.append(f.result())
            except Exception as exc:
                log.warning('Exchange quotes unavailable: %s', exc)
                sources.append({})
    primary = next((x for x in sources if x), {})
    if not primary: raise RuntimeError('All exchanges unavailable')
    rows = []
    for symbol in set().union(*(x.keys() for x in sources)):
        quotes = [x[symbol] for x in sources if symbol in x]
        # Preserve Binance/Kraken priority. KuCoin verifies a pair only when
        # one of those sources is missing; a third quote cannot veto both.
        c = dict(quotes[0])
        c['verified'] = len(quotes)>1 and abs(quotes[0]['price_usd']/quotes[1]['price_usd']-1)<=.03
        c['disputed'] = len(quotes)>1 and not c['verified']
        if c['disputed']: c['price_usd']=None; c['percent_change_24h']=None
        rows.append(c)
    rows.sort(key=lambda c:(c['volume24'],c['symbol']),reverse=True)
    for i,c in enumerate(rows): c['rank']=i+1
    volume=sum(c['volume24'] for c in primary.values())
    exchange=next(iter(primary.values()))['source']
    return {'coins':rows,'global':{'coins_count':len(rows),'total_volume':volume,'btc_volume_share':100*primary.get('BTC',{}).get('volume24',0)/max(1,volume),'exchange':exchange},'primary':exchange,'stale':False}

def text_content(node):
    return ' '.join(''.join(node.itertext()).split()) if node is not None else ''

def tag(node, name):
    return next((child for child in node if child.tag.rsplit('}', 1)[-1] == name), None)

def timestamp(value):
    try:
        return int(email.utils.parsedate_to_datetime(value).timestamp())
    except (ValueError, TypeError, OverflowError):
        try:
            return int(datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp())
        except (ValueError, TypeError, OverflowError):
            return 0

def feed(source, url):
    raw = fetch(url, False)
    # Reject XML with declarations that could expand entities.
    if re.search(br'<!\s*(DOCTYPE|ENTITY)', raw, re.I):
        raise ValueError('Unexpected XML declaration')
    root = ET.fromstring(raw)
    result = []
    for item in root.iter():
        if item.tag.rsplit('}', 1)[-1] not in ('item', 'entry'):
            continue
        title = html.unescape(text_content(tag(item, 'title'))).strip()[:500]
        link = tag(item, 'link')
        address = (link.attrib.get('href') or text_content(link)) if link is not None else ''
        address = address.strip()
        parsed = urllib.parse.urlsplit(address)
        if not title or parsed.scheme not in ('http', 'https') or not parsed.netloc:
            continue
        dt = next((text_content(tag(item, key)) for key in ('pubDate', 'published', 'updated', 'date') if tag(item, key) is not None), '')
        # Headlines only. No article scraping or copied article bodies.
        result.append({'title': title, 'url': address, 'source': source, 'date': timestamp(dt)})
        if len(result) >= 35:
            break
    return result

def news():
    items, statuses = [], {}
    prior = (cache.get('news', {}).get('data') or {}).get('news', [])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(feed, s, u): s for s, u in FEEDS.items()}
        for future in concurrent.futures.as_completed(futures):
            source = futures[future]
            try:
                got = future.result()
                if not got:
                    raise ValueError('Empty feed')
                items.extend(got)
                statuses[source] = '%d headlines' % len(got)
            except Exception:
                old = [x for x in prior if x['source'] == source]
                items.extend(old)
                statuses[source] = 'Cached' if old else 'Unavailable'
    if not items:
        raise RuntimeError('All publisher feeds unavailable')
    seen, seen_url, merged = set(), set(), []
    for item in sorted(items, key=lambda x: x['date'], reverse=True):
        title = re.sub(r'[^a-z0-9]+', ' ', item['title'].casefold()).strip()
        p = urllib.parse.urlsplit(item['url'])
        url = (p.netloc.lower(), p.path.rstrip('/'))
        if title in seen or url in seen_url:
            continue
        seen.add(title)
        seen_url.add(url)
        merged.append(item)
    return {'news': merged, 'statuses': statuses, 'stale': all(x in ('Cached', 'Unavailable') for x in statuses.values())}

def chart(symbol, period, coin=None):
    interval,count = RANGES[period]
    current = (cache.get('market',{}).get('data') or {}).get('coins',[])
    coin = coin or next((c for c in current if c['symbol']==symbol),None)
    if not coin: raise ValueError('No current exchange pair')
    pair,source = coin['pair'],coin['source']
    if source=='Binance':
        data=fetch(BINANCE+'klines?'+urllib.parse.urlencode({'symbol':pair,'interval':{15:'15m',60:'1h',240:'4h',1440:'1d'}[interval],'limit':count}))
        candles=[[float(x[0])/1000]+[float(x[i]) for i in (1,2,3,4,5)] for x in data]
    elif source=='KuCoin':
        end=int(time.time()); start=end-interval*60*(count+1)
        data=kucoin_result('candles?'+urllib.parse.urlencode({'symbol':pair,'type':{15:'15min',60:'1hour',240:'4hour',1440:'1day'}[interval],'startAt':start,'endAt':end}))
        candles=sorted([[float(x[i]) for i in (0,1,3,4,2,5)] for x in data])[-count:]
    elif source=='Kraken':
        result=kraken_result('OHLC?'+urllib.parse.urlencode({'pair':pair,'interval':interval}))
        data=next((v for k,v in result.items() if k!='last'),[])
        candles=[[float(x[i]) for i in (0,1,2,3,4,6)] for x in data[-count:]]
    else: raise ValueError('Unknown chart source')
    candles=[x for x in candles if all(map(math.isfinite,x))]
    if len(candles)<2: raise ValueError('No history')
    return {'candles':candles,'source':source,'pair':pair,'quote':'USDT'}

class Handler(BaseHTTPRequestHandler):
    timeout = 15
    def respond(self, code, body, content_type='application/json; charset=utf-8'):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
        try:
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True
        except OSError as exc:
            if getattr(exc,'winerror',None) not in (10053,10054,10058): raise
            self.close_connection = True

    def do_GET(self):
        host = self.headers.get('Host', '').split(':')[0]
        if host not in ('localhost', '127.0.0.1'):
            self.respond(403, {'error': 'Local host only'})
            return
        p = urllib.parse.urlsplit(self.path)
        try:
            if p.path in ('/', '/crypto_chronicle.html'):
                self.respond(200, (ROOT / 'crypto_chronicle.html').read_bytes(), 'text/html; charset=utf-8')
                return
            if p.path == '/api/health':
                data = {'service': 'framevision-crypto', 'version': VERSION, 'pid': os.getpid(), 'root': str(ROOT), 'providers': diagnostics(), 'cooldowns': cooldowns()}
            elif p.path == '/api/snapshot':
                data = {k:dict(cache[k]['data'],stale=True) for k in ('market','news','fear','fx','bridge') if isinstance(cache.get(k,{}).get('data'),dict)}
            elif p.path == '/api/fx':
                data = currency_data()
            elif p.path == '/api/market':
                data = dict(cached('market', 15, market, 'market'), cooldowns=cooldowns())
            elif p.path == '/api/news':
                data = cached('news', 900, news, 'news')
            elif p.path == '/api/fear':
                data = cached('fear', 3600, lambda: fetch('https://api.alternative.me/fng/?limit=1'), 'fear')
            elif p.path == '/api/chart':
                q = urllib.parse.parse_qs(p.query)
                symbol, period = q.get('symbol', [''])[0], q.get('period', [''])[0]
                if not re.fullmatch(r'[A-Z0-9]{1,16}', symbol) or period not in RANGES:
                    self.respond(400, {'error': 'Invalid asset or period'})
                    return
                current=(cache.get('market',{}).get('data') or {}).get('coins',[])
                coin=next((c for c in current if c['symbol']==symbol),None)
                if not coin or coin.get('disputed'): raise ValueError('No undisputed exchange pair')
                data = cached(('chart', symbol, period, coin['source'], coin['pair']), 30, lambda: chart(symbol, period, coin), 'chart')
            elif p.path == '/favicon.ico':
                self.respond(204, b'', 'image/x-icon')
                return
            else:
                self.respond(404, {'error': 'Not found'})
                return
            self.respond(200, data)
        except Exception as e:
            log.warning('Endpoint %s failed: %s', p.path, e)
            self.respond(502, {'error': str(e)[:160], 'cooldowns': cooldowns()})

    def log_message(self, fmt, *args):
        # No persistent logs or per-request console spam in standalone preview.
        pass

def open_when_ready():
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            health = local_health()
            if (health.get('service') == 'framevision-crypto' and
                health.get('version') == VERSION and health.get('pid') == os.getpid()):
                webbrowser.open(URL)
                return
        except (OSError, ValueError):
            pass
        time.sleep(.2)
    log.error('Browser launch skipped: local server readiness check failed')


if __name__ == '__main__':
    try:
        server.RequestHandlerClass = Handler
        log.info('Server started on %s PID %s', URL, os.getpid())
        print('FrameVision Crypto Chronicle v1.1:', URL, 'PID', os.getpid(),
              '\nPress Ctrl+C to stop.', flush=True)
        if not args.no_browser:
            threading.Thread(target=open_when_ready, daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # Drain outstanding requests before releasing the exclusive port.
        server._threads.join()
        server.server_close()
        log.info('Server stopped PID %s', os.getpid())
