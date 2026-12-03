#!/usr/bin/env python3
"""평가 2 문항 초안 — 한 사람의 Holdout(2025~) 비협찬 영상 자막에서 '제품에 대한 본인 입장'을 LLM으로 찾는다.

.venv-st/bin/python experiments/fittwin/holdout_items.py --person P01 --xlsx ~/Downloads/FitTwin_영상URL_리스트_20261201.xlsx \
    --out data/influencers/pilot_p01p02

브랜드 공식 문구를 받지 않는 축소판(파일럿)용입니다.
  - 정답: 그 사람이 실제로 말한 입장(지지/조건부/거절)과 원문 구절   → mentions.jsonl
  - 트윈에게 주는 것: 찬반을 지운 제품 특징 설명만, 브랜드 이름은 가림   → brands.jsonl (text = 중립 특징 설명)
  - 사람이 확인할 것: 원문 구절·실명 브랜드·영상 시각                     → holdout_items.jsonl (로컬 전용)
LLM이 만든 정답이므로 '미확인 초안'입니다. holdout_items.jsonl을 보고 고친 뒤 다시 실행하지 않고 쓰려면
mentions.jsonl의 polarity를 직접 고치면 됩니다.

한계: 특징을 그 사람의 Holdout 발화에서 뽑으므로, 어떤 특징을 골랐는지에 그 사람의 관점이 조금 묻어납니다.
찬반 말(좋다·별로·실망 등)은 지우게 하고, 남은 설명에 평가어가 있으면 걸러 냅니다.
"""
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments/scripts"))
sys.path.insert(0, HERE)
from llm import LLM                                     # noqa: E402  기존 공용 클라이언트(캐시·재시도)
from ftcommon import CATEGORIES, STANCES, split_of     # noqa: E402
from build_corpus import chunk, mmss                    # noqa: E402

SYSTEM = ("너는 유튜브 자막에서 진행자 본인이 특정 제품에 대해 밝힌 입장을 찾는 코더다. "
          "자막에 없는 것은 만들지 않는다. JSON으로만 답한다.")
USER = """[영상] {title} ({date})
[자막 — 진행자 한 사람의 말. [분:초] 구간]
{transcript}

진행자 본인이 특정 제품(브랜드+제품)을 직접 써 보거나 보고 평가한 곳을 찾아라.
- 브랜드나 제품 이름이 자막에 나와야 한다. 일반론("요즘 쿠션은…")은 빼라.
- 진행자 본인의 평가만. 남의 말 전달, 협찬·광고라고 밝힌 제품은 빼라.
- 같은 제품을 여러 번 말하면 하나로 합치고, 입장이 가장 분명한 구절을 고른다.
- 입장: "지지"(좋다·추천·계속 쓰겠다) / "조건부"(장단점이 섞임, 어떤 사람·상황에만 좋다) / "거절"(별로다·비추천·안 쓰겠다)
- phrase: 입장이 드러나는 자막 문자열을 그대로 복사 (60자 안팎)
- category: {cats} 중 하나
- features: 이 제품이 '어떤 제품인지'를 평가 없이 적은 특징 2~5개 (제형·성분·용도·가격대·디자인 등).
    좋다/별로/아쉽다/최고/실망/추천 같은 평가 말은 넣지 않는다. 예: "촉촉한 크림 제형", "커버력을 내세우는 쿠션", "3만 원대"
- consequences: 제품이 쓰는 사람에게 '해 준다고 내세우는' 결과 0~3개, 평가 없이. 예: "피부 결을 매끈하게 보이게 함"
JSON: {{"items": [{{"brand": 브랜드, "product": 제품명, "category": 범주, "stance": 입장, "phrase": 구절,
                   "t": "분:초", "features": [..], "consequences": [..]}}]}}"""

EVAL_WORDS = re.compile(r"좋|별로|아쉽|최고|최악|실망|추천|비추|만족|불만|괜찮|훌륭|대박|구리|싫|사랑|인생템|최애")


def holdout_videos(xlsx, person):
    """엑셀 '평가2_홀드아웃' 시트에서 그 사람의 영상 id (사람이 고친 분할을 따름)."""
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    rows = list(wb["평가2_홀드아웃"].iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    out = []
    for r in rows[1:]:
        d = dict(zip(head, r))
        if d.get("사람ID") == person and d.get("video_id"):
            out.append(str(d["video_id"]))
    return out


def ask(llm, rec):
    segs = chunk(rec["segments"])
    tr = "\n".join(f"[{mmss(s)}] {t}" for s, t in segs)
    user = USER.format(title=rec["title"], date=rec["upload_date"], transcript=tr, cats=" | ".join(CATEGORIES))
    for max_tokens in (3000, 6000):                                 # 답이 길어 잘리면 한 번 더 길게
        text, meta = llm.chat(system=SYSTEM, user=user, temperature=0, max_tokens=max_tokens, seed=0, json_mode=True)
        try:
            return json.loads(text).get("items") or [], tr
        except Exception:
            continue
    print(f"  {rec['video_id']}: 답을 읽지 못해 건너뜀")
    return [], tr


def norm(s):
    return re.sub(r"\s+", "", s or "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True)
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--raw", default=os.path.join(ROOT, "data/influencers_raw"))
    ap.add_argument("--out", required=True, help="mentions.jsonl·brands.jsonl·holdout_items.jsonl을 쓸 자료 폴더")
    ap.add_argument("--exclude", default="dRfeqRLnya4", help="빼는 영상(쉼표). 기본: 설명란에 유료광고가 있던 평가2 영상")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    sys.path.insert(0, HERE)
    from collect_youtube import sponsor_check                      # 협찬 문구가 있는 영상은 뺀다
    excl = set(x for x in a.exclude.split(",") if x)
    recs = []
    for vid in holdout_videos(os.path.expanduser(a.xlsx), a.person):
        p = os.path.join(a.raw, "videos", vid + ".json")
        if vid in excl or not os.path.exists(p):
            continue
        r = json.load(open(p, encoding="utf-8"))
        sc = sponsor_check(r["excel"], r["title"], r["description"])
        if sc["paid_flag_excel"] or sc["desc_sponsor_kw"] or sc["title_sponsor_kw"] or not r["segments"]:
            continue
        if split_of(r["upload_date"]) != "Holdout":
            continue
        recs.append(r)
    print(f"{a.person} Holdout 비협찬 영상 {len(recs)}편에서 문항 찾기")

    llm = LLM(role="tagger")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:          # 영상끼리는 독립이라 동시에
        res = list(ex.map(lambda r: ask(llm, r), recs))

    items, drop = [], {"구절이 자막에 없음": 0, "형식 오류": 0, "특징 없음": 0}
    for r, (its, tr) in zip(recs, res):
        for it in its:
            if not isinstance(it, dict) or it.get("stance") not in STANCES or not it.get("brand"):
                drop["형식 오류"] += 1
                continue
            if norm(it.get("phrase")) not in norm(tr):                 # 원문에 그대로 있는 구절만 (정답 근거)
                drop["구절이 자막에 없음"] += 1
                continue
            feats = [f for f in it.get("features") or [] if isinstance(f, str) and not EVAL_WORDS.search(f)]
            cons = [c for c in it.get("consequences") or [] if isinstance(c, str) and not EVAL_WORDS.search(c)]
            if not feats:
                drop["특징 없음"] += 1
                continue
            items.append({"video_id": r["video_id"], "date": r["upload_date"], "title": r["title"], "url": r["url"],
                          "brand": it["brand"], "product": it.get("product") or "", "category":
                          it.get("category") if it.get("category") in CATEGORIES else "기타",
                          "stance": it["stance"], "phrase": it["phrase"], "t": it.get("t"),
                          "features": feats, "consequences": cons})
    # 같은 영상의 같은 브랜드·제품은 하나로
    seen, uniq = set(), []
    for it in items:
        k = (it["video_id"], norm(it["brand"]), norm(it["product"]))
        if k not in seen:
            seen.add(k)
            uniq.append(it)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "holdout_items.jsonl"), "w", encoding="utf-8") as fi, \
         open(os.path.join(a.out, "mentions.jsonl"), "w", encoding="utf-8") as fm, \
         open(os.path.join(a.out, "brands.jsonl"), "w", encoding="utf-8") as fb:
        for i, it in enumerate(uniq, 1):
            bid = f"H{i:03d}"                                        # 브랜드 이름은 가림
            it.update({"item_id": bid, "label_status": "LLM 초안(미확인)"})
            text = (f"[{it['category']}] 제품.\n특징: " + "; ".join(it["features"]) +
                    ("\n쓰면: " + "; ".join(it["consequences"]) if it["consequences"] else ""))
            fb.write(json.dumps({"brand_id": bid, "name": f"제품 {bid}", "category": it["category"], "text": text},
                                ensure_ascii=False) + "\n")
            fm.write(json.dumps({"mention_id": f"M{i:03d}", "person": a.person, "brand_id": bid, "date": it["date"],
                                 "sponsored": False, "polarity": it["stance"], "phrase": it["phrase"]},
                                ensure_ascii=False) + "\n")
            fi.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"문항 {len(uniq)}개 · 입장 {dict(Counter(i['stance'] for i in uniq))} · 범주 {dict(Counter(i['category'] for i in uniq))}")
    print(f"뺀 것: {drop}")
    print(f"→ {a.out}/ (mentions.jsonl 정답, brands.jsonl 중립 특징 설명, holdout_items.jsonl 확인용)")


if __name__ == "__main__":
    main()
