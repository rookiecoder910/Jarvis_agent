"""Run from Windows, with a previously verified Termux SSH host key."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

root=Path(__file__).resolve().parent
port=48762

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phone',help='Termux user@address')
    parser.add_argument('--port',type=int,default=8022)
    parser.add_argument('--install', action='store_true', help='Transfer and open the Android installer')
    parser.add_argument('--reconnect', action='store_true',help='Use the already-running mobile-enabled Ultron')
    args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_]+@[a-zA-Z0-9][a-zA-Z0-9.-]*',args.phone):
        parser.error('Use your Termux username and IPv4 address')
    apk=root/'output'/'Luna.apk'
    if args.install and not apk.is_file():
        parser.error('Build output/Luna.apk first')
    if not args.reconnect:
        with socket.socket() as check:
            if check.connect_ex(('127.0.0.1',port))==0:
                parser.error('Mobile port in use. Use --reconnect for an existing paired session.')
        code=f'{secrets.randbelow(100000000):08}'
        exe=Path(sys.executable).with_name('pythonw.exe')
        proc=subprocess.Popen([str(exe),'ultron.py'],cwd=root,env=dict(os.environ,ULTRON_MOBILE_PAIR=code))
        for _ in range(90):
            if proc.poll() is not None:
                raise SystemExit('Ultron closed during startup.')
            with socket.socket() as check:
                if check.connect_ex(('127.0.0.1',port))==0:
                    break
            time.sleep(.6)
        else:
            raise SystemExit('Ultron did not start its bridge.')
        print('Luna pairing code:',code,' (single use, expires in 15 minutes)',flush=True)
    ssh=['ssh','-T','-o','StrictHostKeyChecking=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=25',
         '-o','ServerAliveCountMax=3','-p',str(args.port),'-R',f'127.0.0.1:{port}:127.0.0.1:{port}']
    server=None
    if args.install:
        url='/'+secrets.token_urlsafe(24)+'/Luna.apk'
        payload=apk.read_bytes()
        digest=hashlib.sha256(payload).hexdigest()
        class Installer(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                if self.path!=url:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header('Content-Type','application/vnd.android.package-archive')
                self.send_header('Content-Disposition','attachment; filename="Luna.apk"')
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                print('APK sent over SSH.',flush=True)
        server=HTTPServer(('127.0.0.1',0),Installer)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        ssh.extend(['-R',f'127.0.0.1:48763:127.0.0.1:{server.server_port}'])
        remote=f"""set -e
cd "$HOME"
umask 077
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
curl -fsS --max-time 120 http://127.0.0.1:48763{url} -o "$tmp"
echo "{digest}  $tmp" | sha256sum -c -
mv "$tmp" "Luna-{digest[:10]}.apk"
echo "Verified. Approve installation on Android, then open Luna."
echo 'If no installer appears, run in Termux: termux-open --view ~/Luna-{digest[:10]}.apk'
echo 'Or use your phone browser: http://127.0.0.1:48763{url}'
termux-open --view "$HOME/Luna-{digest[:10]}.apk" || true
echo 'Luna SSH tunnel connected. Keep this window open.'
exec sleep infinity"""
        ssh.extend([args.phone,remote])
    else:
        ssh.extend(['-N',args.phone])
    print('Enter the Termux SSH password here. Typed characters stay hidden.',flush=True)
    try:
        return subprocess.call(ssh)
    finally:
        if server:
            server.shutdown()
            server.server_close()

if __name__=='__main__':
    raise SystemExit(main())
