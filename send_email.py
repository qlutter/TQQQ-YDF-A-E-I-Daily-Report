"""Send the generated report using authenticated SMTP over TLS."""
import os
import smtplib
import ssl
import argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from email.message import EmailMessage

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'runtime')
    p.add_argument('--force',action='store_true')
    args=p.parse_args()
    out=args.out
    report=(out/'report.txt').read_text(encoding='utf-8')
    date=datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat()
    subject=report.splitlines()[0]
    key=subject
    receipt=out/'email_receipt.txt'
    if not args.force and receipt.exists() and receipt.read_text(encoding='utf-8').strip()==key:
        print('Already sent this report date/session');return
    for name in ('SMTP_USER','SMTP_PASSWORD','MAIL_TO'):
        if not os.environ.get(name): raise RuntimeError(f'Missing GitHub secret: {name}')
    user=os.environ['SMTP_USER']
    msg=EmailMessage()
    msg['From']=user;msg['To']=os.environ['MAIL_TO']
    msg['Subject']=subject
    msg.set_content(report)
    host=os.getenv('SMTP_HOST') or 'smtp.gmail.com'
    port=int(os.getenv('SMTP_PORT') or '465')
    ctx=ssl.create_default_context()
    if port==465:
        with smtplib.SMTP_SSL(host,port,context=ctx,timeout=45) as smtp:
            smtp.login(user,os.environ['SMTP_PASSWORD'])
            refused=smtp.send_message(msg)
    else:
        with smtplib.SMTP(host,port,timeout=45) as smtp:
            smtp.ehlo();smtp.starttls(context=ctx);smtp.ehlo()
            smtp.login(user,os.environ['SMTP_PASSWORD'])
            refused=smtp.send_message(msg)
    if refused: raise RuntimeError('SMTP refused one or more recipients')
    receipt.write_text(key+'\n',encoding='utf-8')
    print('SMTP accepted message')

if __name__=='__main__':main()
