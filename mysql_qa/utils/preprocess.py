# 该脚本用于: 文本预处理(多语言分词)
#
# ⚠️ 这是电商版相对教育版【必须改造】的文件之一，也是第一个坑点。
#
# 教育版原实现只有一行: return jieba.lcut(text.lower())
# 直接照搬到跨境电商会出两个问题:
#   1. jieba 对英文的处理是"连续字母算一个词"，不做词形还原
#      → 用户问 "returns" 匹配不到 FAQ 库里的 "return"
#   2. 用中文分词器切英文句子，切出来的词和中文 FAQ 库毫无交集
#      → BM25 分数极低 → 永远落到 RAG → FAQ 库形同虚设
#
# 解决方案: 用 langdetect 检测语言后分流
#   中文 → jieba 分词
#   英文及其他拉丁语系 → nltk 分词 + 去停用词 + Porter 词干还原
#
# 词干还原为什么关键:
#   shipping → ship     returns → return
#   delivery → deliveri policy  → polici
#   不做这一步，同一概念的变形词在 BM25 眼里就是完全不同的词。

import re

import jieba
from langdetect import detect, LangDetectException
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from base.logger import logger

# ─────────────── 语言检测 ───────────────
# 中日韩统一表意文字范围。先做正则兜底，比 langdetect 快且对短文本更稳。
_CJK_RE = re.compile(r'[一-鿿]')


def detect_lang(text: str) -> str:
    """
    检测文本语言，返回 ISO 639-1 两字母代码(zh / en / ja / ko / ...)。

    策略:
      1. 含中文 → 直接判 zh(中英混排时中文优先，跨境电商场景符合预期)
      2. 否则用 langdetect
      3. langdetect 可能返回 zh-cn / en-US 这类带地区的代码，统一截断成两字母
      4. 文本太短导致检测失败(LangDetectException) → 全 ASCII 当英文，否则 unknown
    """
    if not text:
        return 'unknown'
    if _CJK_RE.search(text):
        return 'zh'
    try:
        return detect(text).split('-')[0]
    except LangDetectException:
        return 'en' if text.isascii() else 'unknown'


# ─────────────── 中文分词 ───────────────
#
# ⚠️ 中文必须【也】过滤停用词 —— 这是实测踩出来的坑，不是理论担忧。
#
# 为什么中文停用词比英文更危险:
#   BM25 的 IDF 公式给"罕见词"高权重。像"是""什么""吗""多少"这类疑问/虚词，
#   在小语料里(几百条 FAQ)往往只在少数几条里出现 → 反而被判为"罕见词"→
#   拿到很高的 IDF → 主导打分结果。
#
# 实测症状: 查询"量子纠缠是什么"(与 FAQ 库毫无关系)，
#   因为命中"是""什么"两个词，BM25 给了 0.9735 的高概率，
#   最终误匹配到"退货政策是什么"—— 系统会拿退货政策去回答量子纠缠的问题。
#
# 英文那边我一开始就加了停用词过滤，中文漏了 —— 这个坑很隐蔽，
# 因为中文分词"看起来"是正常的(每个词单看都对)，问题出在权重分配上。

# 中文停用词: 疑问词 / 虚词 / 语气词。原则是【只删不承载检索语义的词】。
# 刻意没有把"到""有""多少"全删 —— 它们在"发到美国""有库存吗"里仍参与语义，
# 只保留最典型的纯功能词，避免误删导致召回下降。
_ZH_STOPWORDS = {
    # 疑问词
    "什么", "怎么", "怎样", "如何", "为什么", "为何", "哪些", "哪个", "哪里",
    "多少", "多久", "是不是", "能不能", "可不可以",
    # 虚词 / 助词
    "是", "的", "了", "着", "过", "吗", "呢", "吧", "啊", "呀", "哦",
    "和", "与", "或", "及", "以及", "但", "但是", "而", "而且",
    "因为", "所以", "如果", "那么", "就", "都", "也", "还", "很", "太",
    "更", "最", "很", "非常", "比较",
    # 代词
    "我", "你", "您", "他", "她", "它", "我们", "你们", "他们", "这", "那",
    "这个", "那个", "这些", "那些", "自己",
    # 常见客套 / 无信息量动词
    "请问", "请", "一下", "一个", "的话", "想知道", "想问", "咨询",
}


def _tokenize_zh(text: str) -> list:
    """jieba 精确模式分词 → 过滤空白 → 过滤停用词"""
    tokens = [t for t in jieba.lcut(text.lower()) if t.strip()]
    return [t for t in tokens if t not in _ZH_STOPWORDS]


# ─────────────── 英文分词 ───────────────
_stemmer = PorterStemmer()

# 停用词表: BM25 的 IDF 会给高频词很低的权重，但停用词仍会稀释匹配信号，
# 且让索引变大。手工维护一份精简表比加载 nltk 全量表更可控。
_EN_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "for", "and", "or", "but", "in", "on", "at", "by",
    "with", "from", "as", "it", "its", "this", "that", "these", "those",
    "i", "you", "my", "me", "we", "our", "he", "she", "they", "them",
    "do", "does", "did", "doing", "have", "has", "had",
    "can", "could", "would", "should", "will", "shall", "may", "might",
    "what", "when", "where", "which", "who", "whom", "why",
    "how", "much", "many", "some", "any", "all", "no", "not",
    "please", "hi", "hello", "thanks", "thank",
}


def _tokenize_en(text: str) -> list:
    """
    英文分词: 小写 → 分词 → 只留字母数字 → 去停用词 → Porter 词干还原。

    词干还原是这一步的核心价值 —— 它让 shipping/shipped/ship 归一到同一个词，
    使 BM25 的词袋模型能跨词形匹配。
    """
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalnum() and t not in _EN_STOPWORDS]
    return [_stemmer.stem(t) for t in tokens]


# ─────────────── 统一入口 ───────────────
def preprocess_text_multilang(text: str) -> tuple:
    """
    多语言分词入口。

    :param text: 待处理文本
    :return: (tokens, lang) —— tokens 是词列表，lang 是语言代码

    为什么要把 lang 一起返回?
      调用方需要语言做两件事:
        1. 判断 FAQ 库里有没有该语言的数据(BM25Search._has_lang_faq)
        2. 决定用哪种语言回答(generate_answer 里注入语言指令)
    """
    if not text or not isinstance(text, str):
        return [], 'unknown'
    text = text.strip()
    if not text:
        return [], 'unknown'

    lang = detect_lang(text)
    if lang == 'zh':
        return _tokenize_zh(text), 'zh'
    if lang == 'en':
        return _tokenize_en(text), 'en'

    # 其他拉丁语系先按英文路径处理 —— Porter 词干对多数拉丁语系有基础效果。
    # 若要正式支持日语/韩语，在此处增加分支(需换用对应的分词器)。
    return _tokenize_en(text), lang


def preprocess_text(text: str) -> list:
    """兼容旧调用: 只要词列表，不要语言"""
    return preprocess_text_multilang(text)[0]


if __name__ == '__main__':
    # 自测: python -m mysql_qa.utils.preprocess
    # ⚠️ 验证重点: 英文必须发生【词干还原】，中文必须【切出词】而不是整句
    print("=" * 72)
    print("多语言分词自测")
    print("=" * 72)

    cases = [
        "发到美国运费多少",
        "寄到德国要交关税吗",
        "How much is shipping to the US?",
        "What is the return policy?",
        "退货政策是什么",
    ]
    for c in cases:
        tokens, lang = preprocess_text_multilang(c)
        print(f"[{lang}] {c}")
        print(f"      → {tokens}")

    print("\n" + "-" * 72)
    print("词干还原验证（这是本文件存在的意义）")
    print("-" * 72)
    for w in ["shipping", "shipped", "ships", "returns", "returned",
              "delivery", "policy", "policies"]:
        print(f"  {w:10s} → {_stemmer.stem(w)}")

    # 断言: 词干还原必须生效
    assert _stemmer.stem("shipping") == "ship", "词干还原失效!"
    assert _stemmer.stem("returns") == "return", "词干还原失效!"

    # 断言: 英文不能退化成"逐字符切分"(这是照搬 jieba 时的典型症状)
    # 注意断言不能要求 token 数 >= 3 —— 停用词被正确剔除后，
    # "How much is shipping to the US?" 只剩 ['ship','us'] 是预期行为
    tokens, _ = preprocess_text_multilang("How much is shipping to the US?")
    assert len(tokens) >= 2, f"英文分词异常，只切出 {len(tokens)} 个词: {tokens}"
    assert all(len(t) > 1 for t in tokens), f"出现单字符 token(逐字符切分症状): {tokens}"

    # 断言: 同一概念的词形变化必须归一到同一个 token(否则 BM25 无法匹配)
    for variants in (["shipping", "shipped", "ships"],
                     ["returns", "returned", "returning"],
                     ["policies", "policy"]):
        stems = {_stemmer.stem(v) for v in variants}
        assert len(stems) == 1, f"词形未归一: {variants} → {stems}"

    # 断言: 中文必须切出多字词，不能整句当一个 token
    zh_tokens, lang = preprocess_text_multilang("发到美国运费多少")
    assert lang == 'zh'
    assert len(zh_tokens) >= 3, f"中文分词异常: {zh_tokens}"

    print("\n全部断言通过")
