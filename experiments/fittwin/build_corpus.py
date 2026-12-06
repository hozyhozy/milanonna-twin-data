"""collect_youtube.py가 받은 결과를 FitTwin 입력 형식으로 바꾼다 (FitTwin 자료 수집 2단계).

분할(어느 시트인지)은 엑셀을 다시 읽어 정합니다. '확인필요' 영상은 엑셀에서 '분할' 칸을
평가1_Train / Train기간_협찬 / 평가2_홀드아웃 / 평가3_협찬 중 하나로 고친 뒤 이 스크립트를 다시 돌리면 반영됩니다.

만드는 것 (--out, 기본 data/influencers/ — 자막 전문이 들어 있으므로 로컬 전용, .gitignore)
  persons.json       사람마다 가명·소개. 이미 있으면 덮어쓰지 않음 (가명은 직접 고쳐 쓰세요)
  real_names.json    G3 기준선용 채널명 (로컬 전용)
  utterances.jsonl   자막 구간. 트윈 구축용 영상만: 평가1_Train(협찬 아님) + Train기간_협찬(sponsored=true)
                     평가2·평가3(2025~) 영상은 넣지 않음 (MR7: Holdout을 트윈 구축에 쓰지 않음)
그리고 --raw 폴더에
  video_meta.csv     모든 영상 한 줄씩: 날짜·조회수·좋아요·댓글 수·수집 시각·상대 조회수·협찬 근거·자막 종류 (평가 3용)
  transcripts/<사람ID>/<분할>/<날짜>_<video_id>.md   사람이 읽는 자막 (평가 2 브랜드 언급 라벨링용)

예)
  .venv-st/bin/python experiments/fittwin/build_corpus.py --xlsx ~/Downloads/FitTwin_영상URL_리스트_20261201.xlsx
"""
import argparse, csv, json, os, statistics
from collections import Counter, defaultdict

import openpyxl

from collect_youtube import sponsor_check            # 키워드 규칙이 바뀌어도 다시 받지 않고 다시 검사

ROOT =os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_SPLITS = {"평가1_Train": False, "Train기간_협찬": True}     # 분할 → sponsored


def excel_splits(xlsx):
    """'전체_영상'이 아니라 분할 시트들에서 video_id → (분할, 행)을 모은다. 사람이 고친 '분할' 칸을 따른다."""
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    out = {}
    for name in ["평가1_Train", "평가2_홀드아웃", "평가3_협찬", "Train기간_협찬", "확인필요"]:
        rows = list(wb[name].iter_rows(values_only=True))
        head = [str(h) for h in rows[0]]
        for r in rows[1:]:
            row = {h: ("" if v is None else v) for h, v in zip(head, r)}
            if row.get("video_id"):
                out[str(row["video_id"])] = (str(row.get("분할") or name), row)
    return out


def chunk(segs, max_sec=60, min_sec=20):
    """자막 구간을 30~60초 정도의 덩어리로 묶는다. 20초가 넘으면 문장이 끝나는 곳에서 끊는다."""
    out, cur, start = [], [], None
    for s, e, t in segs:
        if start is None:
            start = s
        cur.append(t)
        long = e - start
        if long >= max_sec or (long >= min_sec and t.rstrip().endswith(("다", "요", "죠", ".", "?", "!", "까"))):
            out.append((start, " ".join(cur)))
            cur, start = [], None
    if cur:
        out.append((start, " ".join(cur)))
    return out


def mmss(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--raw", default=os.path.join(ROOT, "data/influencers_raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/influencers"))
    a = ap.parse_args()

    splits = excel_splits(os.path.expanduser(a.xlsx))
    vdir = os.path.join(a.raw, "videos")
    recs = [json.load(open(os.path.join(vdir, f), encoding="utf-8")) for f in sorted(os.listdir(vdir)) if f.endswith(".json")]
    os.makedirs(a.out, exist_ok=True)

    # 사람: 가명은 사람이 정하므로 기존 persons.json이 있으면 그대로 두고, 없는 사람만 임시 이름으로 추가
    p_path = os.path.join(a.out, "persons.json")
    persons = json.load(open(p_path, encoding="utf-8")) if os.path.exists(p_path) else {}
    real = {}
    for _, row in splits.values():
        pid = row["사람ID"]
        persons.setdefault(pid, {"pseudonym": f"인플루언서 {pid}", "intro": f"{row['분야']} 분야 유튜버"})
        real[pid] = row["채널명"]
    json.dump(persons, open(p_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(real, open(os.path.join(a.out, "real_names.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 상대 조회수 기준: 사람마다 2025+ 비협찬(평가2) 영상 조회수 중앙값 (엑셀 '요약'과 같은 정의, 수집 시점 값으로 다시 계산)
    base = defaultdict(list)
    for r in recs:
        sp = splits.get(r["video_id"], (r["sheet"],))[0]
        if sp == "평가2_홀드아웃" and r.get("view_count") is not None:
            base[r["person"]].append(r["view_count"])
    base = {p: statistics.median(v) for p, v in base.items()}

    # 엑셀 날짜와 한국 시간 날짜가 분할 경계(FitTwin Dev 시작, Holdout 시작)를 사이에 두고 갈리는 영상
    cross = [(r["video_id"], str(splits.get(r["video_id"], ("", r["excel"]))[1].get("업로드일")), r["upload_date"])
             for r in recs if r.get("upload_date")]
    cross = [c for c in cross if c[1] and any((c[1] < b) != (c[2] < b) for b in ("2024-07-01", "2025-01-01"))]  # 엑셀 날짜가 빈 영상은 한국 시간 날짜로 나눔

    n_utt, stat, meta, recheck = 0, Counter(), [], []
    tdir = os.path.join(a.raw, "transcripts")
    with open(os.path.join(a.out, "utterances.jsonl"), "w", encoding="utf-8") as uf:
        for r in recs:
            sp, row = splits.get(r["video_id"], (r["sheet"], r["excel"]))
            date = r.get("upload_date") or str(row.get("업로드일"))
            sc, sub = sponsor_check(row, r["title"], r["description"]), r["subtitle"]
            kw = bool(sc["desc_sponsor_kw"] or sc["title_sponsor_kw"])
            # (12/06 결정) 날짜는 한국 시간, 협찬 문구가 있으면 협찬. '확인필요' 영상도 이 규칙으로 분할을 정한다
            if sp.startswith("확인필요(설명란 광고문구)"):              # 엑셀이 설명란 광고 문구로 표시 → 협찬
                sp = "Train기간_협찬" if date < "2025-01-01" else "평가3_협찬(협찬문구)"
            elif sp.startswith("확인필요"):                              # 조회 실패 등 → 한국 시간 날짜로 나눔
                sp = ("Train기간_협찬" if kw else "평가1_Train") if date < "2025-01-01" else \
                     ("평가3_협찬(협찬문구)" if kw else "평가2_홀드아웃")
            # 엑셀은 비협찬 시트인데 설명란·제목에 협찬 문구가 있는 영상 → 다시 볼 목록. Train이면 협찬으로 보고 추출에서 뺀다
            sp_flag = TRAIN_SPLITS.get(sp)
            if sp in ("평가1_Train", "평가2_홀드아웃") and kw:
                recheck.append({"video_id": r["video_id"], "person": r["person"], "split": sp, "upload_date": date,
                                "keywords": "|".join(sc["desc_sponsor_kw"] + sc["title_sponsor_kw"]),
                                "action": "utterances에서 sponsored=true" if sp == "평가1_Train" else "평가2(Holdout) 후보에서 뺌 (협찬으로 봄)",
                                "lines": " / ".join(l.strip()[:150] for l in (r["description"] or "").splitlines()
                                                     if any(k in l for k in sc["desc_sponsor_kw"]))[:400],
                                "url": r["url"]})
                if sp == "평가1_Train":
                    sp_flag = True
                else:                                            # 평가2 → Holdout 후보에서 뺌
                    sp = "평가3_협찬(협찬문구)"
            rel = round(r["view_count"] / base[r["person"]], 3) if date >= "2025-01-01" and r.get("view_count") is not None and base.get(r["person"]) else None
            meta.append({"video_id": r["video_id"], "person": r["person"], "split": sp, "upload_date": date,
                         "collected_at": r["collected_at"], "title": r["title"], "duration_min": round((r["duration_sec"] or 0) / 60, 1),
                         "view_count": r["view_count"], "like_count": r["like_count"], "comment_count": r["comment_count"],
                         "relative_views": rel, "paid_flag_excel": sc["paid_flag_excel"],
                         "desc_sponsor_kw": "|".join(sc["desc_sponsor_kw"]), "desc_non_sponsor_kw": "|".join(sc["desc_non_sponsor_kw"]),
                         "desc_affiliate_kw": "|".join(sc["desc_affiliate_kw"]), "sponsor_basis": "|".join(sc["basis"]),
                         "subtitle_kind": sub["kind"], "n_segments": sub["n_segments"], "comments_fetched": r.get("comments_fetched", "")})
            chunks = chunk(r["segments"])
            if chunks:                                           # 사람이 읽는 자막 (라벨링용)
                d = os.path.join(tdir, r["person"], sp.split("(")[0])
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{date}_{r['video_id']}.md"), "w", encoding="utf-8") as f:
                    f.write(f"# {r['title']}\n\n- {r['url']}\n- 업로드 {date} · 분할 {sp} · 자막 {sub['kind']} · 협찬 근거 {sc['basis'] or '없음'}\n\n")
                    f.write("\n\n".join(f"[{mmss(s)}] {t}" for s, t in chunks) + "\n")
            if sp not in TRAIN_SPLITS:                            # 트윈 구축에 쓰지 않는 영상
                stat["제외 " + sp.split("(")[0]] += 1
                continue
            if not chunks:
                stat["자막 없음(Train)"] += 1
                continue
            stat["구축용 영상"] += 1
            for i, (s, t) in enumerate(chunks):
                uf.write(json.dumps({"utt_id": f"{r['video_id']}_{i:03d}", "person": r["person"], "video_id": r["video_id"],
                                     "date": date, "sponsored": sp_flag, "question": None, "text": t,
                                     "t_start": s, "subtitle_kind": sub["kind"]}, ensure_ascii=False) + "\n")
                n_utt += 1

    with open(os.path.join(a.raw, "video_meta.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    rc_path = os.path.join(a.raw, "sponsor_recheck.csv")
    with open(rc_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "person", "split", "upload_date", "keywords", "action", "lines", "url"])
        w.writeheader()
        w.writerows(recheck)
    missing = [v for v in splits if not os.path.exists(os.path.join(vdir, v + ".json"))]
    print(f"받은 영상 {len(recs)}편 / 엑셀 {len(splits)}편 (아직 안 받은 영상 {len(missing)}편)")
    print(f"utterances.jsonl {n_utt}구간 · {dict(stat)}")
    print(f"→ {os.path.relpath(a.out, ROOT)}/ (persons.json, real_names.json, utterances.jsonl)")
    print(f"→ {os.path.relpath(a.raw, ROOT)}/ (video_meta.csv, transcripts/)")
    if recheck:
        c = Counter(x["split"] for x in recheck)
        print(f"주의: 엑셀은 비협찬인데 설명란·제목에 협찬 문구가 있는 영상 {len(recheck)}편 {dict(c)} → {os.path.relpath(rc_path, ROOT)}")
        print("  평가1_Train 영상은 sponsored=true로 넣어 추출에서 뺐고, 평가2 영상은 Holdout 후보에서 뺐습니다 (협찬으로 봄).")
    if cross:
        print(f"주의: 엑셀 날짜와 한국 시간 날짜가 분할 경계를 사이에 두고 다른 영상 {len(cross)}편 (video_id, 엑셀, KST): {cross}")
        print("  FitTwin은 KST 날짜로 Train/Dev/Holdout을 나눕니다. 엑셀 시트 분할을 고칠지 확인하세요.")
    print("persons.json의 가명이 '인플루언서 P01' 같은 임시 이름이면 직접 정해서 고쳐 주세요.")


if __name__ == "__main__":
    main()
