"""엑셀 영상 목록(시트별)을 읽어 유튜브에서 영상 정보·자막·댓글을 받는다 (FitTwin 자료 수집 1단계).

수집 항목은 '데이터수집_항목정리_1201.md' 기준입니다.
  영상마다  업로드 날짜, 수집 시각, 제목, 설명란, 길이, 조회수·좋아요·댓글 수, 협찬 판별 근거
  자막     한국어 자막 전문 + 시간 (수동 자막 우선, 없으면 자동 자막) — 종류(manual/auto)를 기록
  댓글     --comment-sheets 의 영상만 (기본: 평가3_협찬). 내용·날짜·좋아요 수만, 작성자 ID·이름은 저장하지 않음
  채널     사람마다 구독자 수 + 수집 날짜 (channels.json)

협찬 여부: yt-dlp는 YouTube의 '유료 광고 포함' 값을 주지 않으므로 엑셀의 '유료광고 표시(YouTube)'를 1차 기준으로 쓰고,
설명란·제목 키워드를 이 스크립트가 다시 검사해 둘 다 기록합니다 (sponsor_check).

결과는 실명·자막 전문·댓글이 들어 있으므로 로컬 전용 폴더(기본 data/influencers_raw/, .gitignore)에 저장합니다.
  videos/<video_id>.json   영상 한 편의 모든 수집 결과
  subs/<video_id>.<lang>.json3   받은 자막 원본
  channels.json            사람별 채널 정보
  errors.jsonl             실패한 영상 (다시 실행하면 재시도)

중간에 끊겨도 다시 실행하면 이미 받은 영상은 건너뜁니다 (--force 로 다시 받기).

예)
  # 시험: 시트마다 2편씩
  .venv-st/bin/python experiments/fittwin/collect_youtube.py --xlsx ~/Downloads/FitTwin_영상URL_리스트_20261201.xlsx --limit 2
  # 평가3 협찬 시트만, 댓글 포함
  .venv-st/bin/python experiments/fittwin/collect_youtube.py --xlsx <엑셀> --sheets 평가3_협찬
  # 한 사람씩 나눠서
  .venv-st/bin/python experiments/fittwin/collect_youtube.py --xlsx <엑셀> --persons P01,P02
"""
import argparse, json, os, random, re, sys, time
from collections import Counter
from datetime import datetime, timedelta, timezone

import openpyxl
import yt_dlp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KST = timezone(timedelta(hours=9))
ALL_SHEETS = ["평가1_Train", "평가2_홀드아웃", "평가3_협찬", "Train기간_협찬", "확인필요"]

# 협찬 키워드. '협찬 문의'처럼 연락처 줄에 나오는 말은 협찬 근거가 아니므로 그런 줄은 건너뛴다.
SPONSOR_KW = ["유료광고", "유료 광고", "유료광고포함", "제작지원", "제작 지원", "협찬", "광고 포함", "브랜디드", "원고료",
              "지원받아", "지원 받아", "제공받아", "제공 받아", "PPL", "#광고", "[광고]", "(광고)", "#AD", "[AD]", "paid promotion",
              "sponsored by"]
NON_SPONSOR_KW = ["내돈내산", "광고 아닙니다", "광고가 아닙니다", "광고 아님", "유료광고를 포함하지", "유료 광고를 포함하지",
                  "협찬 없", "협찬 아닙니다", "협찬이 아닙니다", "광고 없", "NO광고", "NO협찬", "노광고", "노협찬",
                  "광고로 제작되지 않", "광고나 협찬 없", "협찬없", "광고없", "협찬이나 광고 없", "광고나 협찬없"]
AFFILIATE_KW = ["쿠팡 파트너스", "쿠팡파트너스", "수수료를 제공받", "수수료를 받", "파트너스 활동"]
CONTACT_LINE = re.compile(r"문의|비즈니스|business|contact|e-?mail|메일|@\w", re.I)
# "나중에 브랜드가 사용 계약을 하면 그동안만 '유료 광고 포함' 표시가 붙는다" 같은 채널 공통 안내 → 협찬 근거로 보지 않음
LICENSE_LINE = re.compile(r"사용 계약 요청|사용 기간 동안|사용 기간이 끝나면|엠블럼 사용 기간")
# 협찬 키워드와 같은 줄에 있으면 '협찬이 아니다'라는 뜻이 되는 말 (대소문자 구분: NO)
NEG_LINE = re.compile(r"않|아닙|아님|아니에|안 ?받|없이|없습|없어|없는|없음|NO[!\s광협]")
HANGUL = re.compile("[가-힣]")
MIN_HANGUL = 0.3          # 자막 구간 중 한글이 든 구간이 이보다 적으면 한국어 자막이 아니라고 보고 다음 후보로


COOLDOWN_MIN = [20, 40, 60]                    # 유튜브가 막으면 이만큼(분) 쉬고 재시도, 다 쓰면 멈춤


class BotCheck(Exception):
    """유튜브가 로그인(봇 확인)을 요구할 때. 요청 과다와 같이 오래 쉬었다가 다시 시도한다."""


def read_sheets(xlsx, sheets, persons):
    """시트마다 행을 읽어 영상 목록을 만든다. 한 영상은 한 시트에만 있다(엑셀 '안내' 기준)."""
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    videos, seen = [], set()
    for name in sheets:
        if name not in wb.sheetnames:
            sys.exit(f"엑셀에 '{name}' 시트가 없습니다. 있는 시트: {wb.sheetnames}")
        rows = list(wb[name].iter_rows(values_only=True))
        head = [str(h) for h in rows[0]]
        for r in rows[1:]:
            row = {h: ("" if v is None else v) for h, v in zip(head, r)}
            vid = str(row.get("video_id") or "").strip()
            if not vid or vid in seen or (persons and row["사람ID"] not in persons):
                continue
            seen.add(vid)
            videos.append({"sheet": name, "video_id": vid, "person": row["사람ID"], "excel": row})
    return videos


def kw_in(word, line):
    """'PPL' 같은 영어 대문자 약어는 대소문자 구분 + 단어 단위('apply' 속 ppl 오탐 방지), 나머지는 포함 여부."""
    if word.isascii() and word.isalpha() and word.isupper():
        return re.search(rf"(?<![A-Za-z]){word}(?![A-Za-z])", line) is not None
    return word.lower() in line.lower()


def keyword_hits(text, words, use_neg=True):
    """키워드가 나온 줄을 찾되, 연락처·문의 줄은 뺀다.
    협찬 키워드는 부정문 줄("'유료광고'를 포함하지 않습니다", "협찬 안 받습니다", "광고 NO!")에서는 세지 않고,
    그런 줄은 비협찬 선언('협찬 부정문')으로 센다. 제목은 여러 말이 한 줄에 섞여 있어 부정문 규칙을 쓰지 않는다(use_neg=False)."""
    hits = []
    for line in (text or "").splitlines():
        if CONTACT_LINE.search(line):
            continue
        negated = use_neg and NEG_LINE.search(line) and any(kw_in(w, line) for w in SPONSOR_KW)
        if words is NON_SPONSOR_KW:
            hits += [w for w in words if kw_in(w, line)] + (["협찬 부정문"] if negated else [])
            continue
        if LICENSE_LINE.search(line) or negated:
            continue
        for neg in sorted(NON_SPONSOR_KW, key=len, reverse=True):     # '#NO협찬' 같은 표현은 지우고 찾는다
            line = re.sub(re.escape(neg), " ", line, flags=re.I)
        hits += [w for w in words if kw_in(w, line)]
    return sorted(set(hits))


def sponsor_check(excel, title, desc):
    """협찬 판별 근거를 모두 남긴다. 최종 판정은 엑셀 '분할'(사람이 확인한 값)을 따른다."""
    api_flag = str(excel.get("유료광고 표시(YouTube)", "")).strip().upper() == "Y"
    s_desc, s_title = keyword_hits(desc, SPONSOR_KW), keyword_hits(title, SPONSOR_KW, use_neg=False)
    basis = (["유료광고 표시"] if api_flag else []) + (["설명란 키워드"] if s_desc else []) + (["제목 키워드"] if s_title else [])
    return {"paid_flag_excel": api_flag, "desc_sponsor_kw": s_desc, "title_sponsor_kw": s_title,
            "desc_non_sponsor_kw": keyword_hits(desc, NON_SPONSOR_KW), "desc_affiliate_kw": keyword_hits(desc, AFFILIATE_KW),
            "sponsored_any": bool(basis), "basis": basis}


def subtitle_candidates(info):
    """한국어 자막 후보를 우선순위대로: 수동 ko → 자동 ko-orig(원래 말) → 자동 ko(다른 언어에서 번역일 수 있음)."""
    manual, auto = info.get("subtitles") or {}, info.get("automatic_captions") or {}
    out = [("manual", lang, manual[lang]) for lang in sorted(manual) if lang == "ko" or lang.startswith("ko-")]
    for lang in ["ko-orig", "ko"]:
        if lang in auto:
            kind = "auto" if lang == "ko-orig" or not any(k.endswith("-orig") for k in auto) else "auto_translated"
            out.append((kind, lang, auto[lang]))
    return out


def hangul_ratio(segs):
    """한글이 들어 있는 구간 비율. 'ko'라고 달린 수동 자막이 실제로는 영어 번역인 경우를 거르는 데 씀."""
    return sum(1 for s in segs if HANGUL.search(s[2])) / len(segs) if segs else 0.0


def parse_json3(raw):
    """json3 자막 → [[시작초, 끝초, 글]]. 자동 자막도 json3에는 롤링 중복이 없다."""
    segs = []
    for ev in json.loads(raw).get("events", []):
        text = "".join(s.get("utf8", "") for s in ev.get("segs") or []).replace("\n", " ").strip()
        if not text:
            continue
        start = ev.get("tStartMs", 0) / 1000
        segs.append([round(start, 2), round(start + ev.get("dDurationMs", 0) / 1000, 2), text])
    return segs


def fetch_subtitle(ydl, info, subs_dir):
    """후보를 차례로 받아, 한글이 충분한 첫 자막을 저장하고 구간 목록을 돌려준다."""
    skipped = []
    for kind, lang, fmts in subtitle_candidates(info):
        fmt = next((f for f in fmts if f.get("ext") == "json3"), None)
        if not fmt:
            skipped.append(f"{kind}:{lang} json3 없음")
            continue
        raw = ydl.urlopen(fmt["url"]).read().decode("utf-8")
        segs = parse_json3(raw)
        ratio = hangul_ratio(segs)
        if ratio < MIN_HANGUL:
            skipped.append(f"{kind}:{lang} 한글 {ratio:.0%}")
            continue
        path = os.path.join(subs_dir, f"{info['id']}.{lang}.json3")
        open(path, "w", encoding="utf-8").write(raw)
        return {"kind": kind, "lang": lang, "file": os.path.relpath(path, ROOT), "n_segments": len(segs),
                "hangul_ratio": round(ratio, 2), "skipped": skipped}, segs
    return {"kind": "none", "lang": None, "file": None, "n_segments": 0, "skipped": skipped}, []


def clean_comments(info):
    """댓글에서 내용·날짜·좋아요 수만 남긴다. 작성자 이름·ID·사진은 저장하지 않는다."""
    out = []
    for c in info.get("comments") or []:
        ts = c.get("timestamp")
        out.append({"text": c.get("text", ""), "date": datetime.fromtimestamp(ts, KST).strftime("%Y-%m-%d") if ts else None,
                    "like_count": c.get("like_count"), "is_reply": c.get("parent", "root") != "root",
                    "by_uploader": bool(c.get("author_is_uploader")), "pinned": bool(c.get("is_pinned"))})
    return out


def make_ydl(with_comments, max_comments, cookies_browser):
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noprogress": True,
            "extractor_args": {"youtube": {"comment_sort": ["top"],
                                           "max_comments": [str(max_comments), str(max_comments), "0", "0"]}}}
    if with_comments:
        opts["getcomments"] = True
    if cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)
    return yt_dlp.YoutubeDL(opts)


def collect_one(v, ydl, subs_dir, want_comments):
    url = v["excel"].get("URL") or f"https://www.youtube.com/watch?v={v['video_id']}"
    try:
        info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        if "confirm you" in str(e) and "bot" in str(e):
            raise BotCheck(str(e))
        raise
    sub_meta, segs = fetch_subtitle(ydl, info, subs_dir)
    up, ts = info.get("upload_date") or "", info.get("timestamp")
    rec = {
        "video_id": info["id"], "person": v["person"], "sheet": v["sheet"], "split_excel": v["excel"].get("분할"),
        "url": url, "collected_at": datetime.now(KST).isoformat(timespec="seconds"),
        # 공개 시각을 한국 시간 날짜로. 엑셀 '업로드일'은 하루 이른 경우가 있음(미국 시간 기준으로 보임)
        "upload_date": datetime.fromtimestamp(ts, KST).strftime("%Y-%m-%d") if ts else (f"{up[:4]}-{up[4:6]}-{up[6:]}" if len(up) == 8 else None),
        "published_at": datetime.fromtimestamp(ts, KST).isoformat() if ts else None,
        "title": info.get("title"), "description": info.get("description"),
        "duration_sec": info.get("duration"), "view_count": info.get("view_count"),
        "like_count": info.get("like_count"), "comment_count": info.get("comment_count"),
        "channel_id": info.get("channel_id"), "channel": info.get("channel"),
        "channel_follower_count": info.get("channel_follower_count"),
        "categories": info.get("categories"), "tags": info.get("tags"), "availability": info.get("availability"),
        "sponsor_check": sponsor_check(v["excel"], info.get("title"), info.get("description")),
        "subtitle": sub_meta, "segments": segs,
        "excel": {k: v["excel"][k] for k in v["excel"]},
    }
    if want_comments:
        rec["comments"] = clean_comments(info)
        rec["comments_fetched"] = len(rec["comments"])
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", required=True, help="영상 URL 리스트 엑셀")
    ap.add_argument("--sheets", default=",".join(ALL_SHEETS), help="받을 시트(쉼표). 기본: 분할 시트 5개 전부")
    ap.add_argument("--persons", default="", help="사람ID만 골라 받기 (예: P01,P02)")
    ap.add_argument("--limit", type=int, default=0, help="시트마다 앞에서 N편만 (시험용)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/influencers_raw"))
    ap.add_argument("--comment-sheets", default="평가3_협찬", help="댓글을 받을 시트(쉼표). 비우면 댓글 안 받음")
    ap.add_argument("--max-comments", type=int, default=300, help="영상마다 받을 최대 댓글 수 (좋아요 많은 순)")
    ap.add_argument("--sleep", type=float, default=5.0, help="영상 사이 쉬는 시간(초). 실제는 이 값의 0.5~1.5배")
    ap.add_argument("--cookies-from-browser", default="", help="봇 확인이 뜰 때만: chrome / safari 등")
    ap.add_argument("--force", action="store_true", help="이미 받은 영상도 다시 받기")
    ap.add_argument("--skip", default="", help="건너뛸 영상 ID(쉼표). 받을 때마다 유튜브가 '요청 과다'로 거절하는 영상용")
    a = ap.parse_args()

    sheets = [s for s in a.sheets.split(",") if s]
    persons = {p for p in a.persons.split(",") if p}
    comment_sheets = {s for s in a.comment_sheets.split(",") if s}
    vdir, sdir = os.path.join(a.out, "videos"), os.path.join(a.out, "subs")
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(sdir, exist_ok=True)

    videos = read_sheets(os.path.expanduser(a.xlsx), sheets, persons)
    if a.limit:
        per = Counter()
        videos = [v for v in videos if (per.update([v["sheet"]]) or per[v["sheet"]] <= a.limit)]
    todo = [v for v in videos if a.force or not os.path.exists(os.path.join(vdir, v["video_id"] + ".json"))]
    skip = {x.strip() for x in a.skip.split(",") if x.strip()}
    if skip:
        n0 = len(todo)
        todo = [v for v in todo if v["video_id"] not in skip]
        print(f"건너뜀 {n0 - len(todo)}편 (--skip)")
    print(f"대상 {len(videos)}편 (시트별 {dict(Counter(v['sheet'] for v in videos))}) · 이미 받음 {len(videos) - len(todo)} · 이번에 받을 것 {len(todo)}")

    ydl_plain = make_ydl(False, a.max_comments, a.cookies_from_browser)
    ydl_cmt = make_ydl(True, a.max_comments, a.cookies_from_browser) if comment_sheets else None
    ch_path = os.path.join(a.out, "channels.json")
    channels = json.load(open(ch_path, encoding="utf-8")) if os.path.exists(ch_path) else {}
    stat, err_f = Counter(), open(os.path.join(a.out, "errors.jsonl"), "a", encoding="utf-8")
    t0 = time.time()
    cool = 0                                                          # 연속으로 쉰 횟수 (성공하면 0)
    rl_streak = 0                                                     # 성공 없이 연달아 429 를 받은 영상 수
    for n, v in enumerate(todo, 1):
        want_c = v["sheet"] in comment_sheets
        tries = 0
        while True:
            try:
                rec = collect_one(v, ydl_cmt if want_c else ydl_plain, sdir, want_c)
                cool = rl_streak = 0
                break
            except Exception as e:
                msg = str(e)
                # 유튜브가 요청을 막음(429·"rate-limited"·봇 확인) → 실패로 넘기지 않고 오래 쉬었다가 같은 영상부터 다시
                if isinstance(e, BotCheck) or "rate-limited" in msg or "429" in msg:
                    # 바로 앞 영상이 성공했으면 이 영상만의 문제일 수 있다 (예: rGFhkauJJqw 는 늘 429).
                    # 쉬지 않고 실패로 적고 다음 영상으로. 두 편 연달아 막히면 그때 진짜 제한으로 보고 쉰다.
                    if not isinstance(e, BotCheck) and rl_streak == 0:
                        rl_streak = 1
                        rec = None
                        stat["실패(이 영상만 거절?)"] += 1
                        err_f.write(json.dumps({"video_id": v["video_id"], "sheet": v["sheet"], "person": v["person"],
                                                "at": datetime.now(KST).isoformat(timespec="seconds"),
                                                "error": "[이 영상만 429?] " + msg[:480]}, ensure_ascii=False) + "\n")
                        err_f.flush()
                        break
                    if cool >= len(COOLDOWN_MIN):
                        err_f.close()
                        print(f"\n유튜브 제한이 {sum(COOLDOWN_MIN)}분 넘게 풀리지 않아 멈춥니다. 몇 시간 뒤 같은 명령으로 다시 실행하세요. "
                              "받은 영상은 건너뛰고 이어서 받습니다.", flush=True)
                        sys.exit(2)
                    wait = COOLDOWN_MIN[cool]
                    cool += 1
                    print(f"  유튜브가 요청을 제한했습니다 ({'봇 확인' if isinstance(e, BotCheck) else '요청 과다'}) → "
                          f"{wait}분 쉬고 {v['video_id']}부터 다시 ({datetime.now(KST):%H:%M})", flush=True)
                    time.sleep(wait * 60)
                    continue
                if tries < 2 and ("timed out" in msg.lower() or "Temporary" in msg):
                    tries += 1
                    time.sleep(60 * tries)
                    continue
                rec = None
                stat["실패"] += 1
                err_f.write(json.dumps({"video_id": v["video_id"], "sheet": v["sheet"], "person": v["person"],
                                        "at": datetime.now(KST).isoformat(timespec="seconds"), "error": msg[:500]},
                                       ensure_ascii=False) + "\n")
                err_f.flush()
                break
        if rec:
            json.dump(rec, open(os.path.join(vdir, v["video_id"] + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            stat["성공"] += 1
            stat["자막 " + rec["subtitle"]["kind"]] += 1
            if rec["channel_follower_count"] is not None:      # 사람마다 최신 구독자 수와 그 날짜
                channels[v["person"]] = {"channel_id": rec["channel_id"], "channel": rec["channel"],
                                         "handle": v["excel"].get("핸들"), "field": v["excel"].get("분야"),
                                         "subscribers": rec["channel_follower_count"], "collected_at": rec["collected_at"]}
                json.dump(channels, open(ch_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        left = (time.time() - t0) / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {v['sheet']} {v['person']} {v['video_id']} "
              f"{'자막 ' + rec['subtitle']['kind'] if rec else '실패'}"
              f"{' 댓글 ' + str(rec['comments_fetched']) if rec and want_c else ''} · 남은 시간 약 {left:.0f}분", flush=True)
        if n < len(todo):
            time.sleep(a.sleep * random.uniform(0.5, 1.5))
    err_f.close()
    print(f"\n완료: {dict(stat)} → {os.path.relpath(a.out, ROOT)}/")
    if stat["실패"] or stat["실패(이 영상만 거절?)"]:
        print("실패한 영상은 errors.jsonl 에 있습니다. 같은 명령을 다시 실행하면 재시도합니다.")


if __name__ == "__main__":
    main()
