"""
Контрольные точки на Hugging Face без накопления старых версий.

Каждое сохранение state.pt (~2 ГБ) в одном репозитории остаётся в его истории, а HF освобождает место
от удалённых версий с большой задержкой — бесплатный лимит приватного хранилища быстро кончается.
Поэтому у прогона два собственных репозитория-слота: новое состояние пишется в слот, где его нет,
затем другой слот удаляется целиком (удаление репозитория освобождает место сразу). В любой момент на
HF есть хотя бы одна целая контрольная точка.
"""
import json, os, tempfile
from huggingface_hub import HfApi, hf_hub_download
try:
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
except ImportError:
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError


def _slots(base, run):
    return [f"{base}-{run}-a", f"{base}-{run}-b"]


def _is_not_found(exc):
    if isinstance(exc, (RepositoryNotFoundError, EntryNotFoundError, RevisionNotFoundError)):
        return True
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None) == 404


def _meta(api, repo):
    try:
        p = hf_hub_download(repo, "meta.json", token=api.token)
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        if _is_not_found(e):
            return None
        raise


def save(base, run, out_dir, files, it):
    api = HfApi()
    slots = _slots(base, run)
    metas = [_meta(api, r) for r in slots]
    cur = max(range(2), key=lambda i: -1 if metas[i] is None else metas[i]["it"]) if any(metas) else None
    tgt = slots[1 - cur] if cur is not None else slots[0]
    if api.repo_exists(tgt):
        api.delete_repo(tgt)
    api.create_repo(tgt, private=True, exist_ok=True)
    for f in files:
        api.upload_file(path_or_fileobj=os.path.join(out_dir, f), path_in_repo=f, repo_id=tgt, commit_message=f"step {it}")
    with tempfile.TemporaryDirectory() as tmp:
        meta = os.path.join(tmp, "meta.json")
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"it": it}, f)
        api.upload_file(path_or_fileobj=meta, path_in_repo="meta.json", repo_id=tgt, commit_message=f"step {it}")
    if cur is not None:
        api.delete_repo(slots[cur])


def load(base, run, out_dir, files):
    """Скачать самое свежее состояние прогона в out_dir. -> шаг или None."""
    api = HfApi()
    best = None
    for r in _slots(base, run):
        m = _meta(api, r)
        if m and (best is None or m["it"] > best[1]):
            best = (r, m["it"])
    if best is None:
        return None
    os.makedirs(out_dir, exist_ok=True)
    for f in files:
        hf_hub_download(best[0], f, local_dir=out_dir, token=api.token)
    return best[1]


def check(base, run):
    """Проверить запись: создать и удалить пробный репозиторий прогона."""
    api = HfApi()
    r = f"{base}-{run}-probe"
    api.create_repo(r, private=True, exist_ok=True)
    api.delete_repo(r)
