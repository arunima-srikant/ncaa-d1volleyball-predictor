"""Retake the README screenshots. Serve docs/ on :8000 and the API on :8001 first (see the README), then run this from the repo root."""
from playwright.sync_api import sync_playwright
B='http://127.0.0.1:8000/'; A='?api=http://127.0.0.1:8001'
O='assets/screens/'
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
    pg=b.new_page(viewport={'width':1100,'height':900}); errs=[]
    pg.on('pageerror',lambda e:errs.append(str(e)))
    # predictor
    pg.goto(B+'index.html'+A); pg.wait_for_timeout(1500)
    pg.fill('#team-a','Nebraska'); pg.fill('#team-b','Wisconsin')
    pg.dispatch_event('#team-a','change'); pg.dispatch_event('#team-b','change'); pg.wait_for_timeout(2500)
    pg.screenshot(path=O+'predictor.png',full_page=True)
    # simulator
    pg.goto(B+'simulator.html'+A); pg.wait_for_timeout(1500)
    pg.screenshot(path=O+'simulator-setup.png')
    # tournament
    pg.goto(B+'tournament.html'); pg.wait_for_timeout(1500); pg.screenshot(path=O+'tournament.png',full_page=True)
    pg.goto(B+'styles.html'); pg.wait_for_timeout(1500); pg.screenshot(path=O+'styles.png',full_page=True)
    pg.goto(B+'monitor.html'); pg.wait_for_timeout(1500); pg.screenshot(path=O+'monitor.png',full_page=True)
    pg.goto(B+'tracker.html'); pg.wait_for_timeout(1500)
    pg.select_option('#r-season','2025-2026'); pg.wait_for_timeout(1000)
    pg.click('#r-play'); pg.wait_for_timeout(1500); pg.click('#r-play')
    pg.screenshot(path=O+'tracker-replay.png',full_page=True)
    print(errs); b.close()
