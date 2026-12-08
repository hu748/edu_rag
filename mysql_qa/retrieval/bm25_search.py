# 该脚本用于: BM25 检索 —— FAQ 库的稀疏检索与阈值判定
#
# ═══════════════════════════════════════════════════════════════════
# BM25 算法原理（理解这个，才知道阈值 0.85 是什么含义）
# ═══════════════════════════════════════════════════════════════════
#
# BM25 是信息检索里的经典排序算法，本质是"带饱和与长度归一化的词频加权"。
#
#   score(D, Q) = Σ_i  IDF(q_i) · ────────────────────────────────
#                                    f(q_i,D) + k1 · (1 - b + b·|D|/avgdl)
#                                  f(q_i,D) · (k1 + 1)
#
#   其中:
#     N        语料库文档总数
#     n(q_i)   包含词 q_i 的文档数
#     f(q_i,D) 词 q_i 在文档 D 中的出现次数(词频 TF)
#     |D|      文档 D 的长度
#     avgdl    所有文档的平均长度
#     k1       词频饱和系数(rank_bm25 默认 1.5)
#     b        长度归一化系数(rank_bm25 默认 0.75)
#
#   IDF(q_i) = ln( (N - n(q_i) + 0.5) / (n(q_i) + 0.5) + 1 )
#
# 三个设计要点(每个都在解决一个具体问题):
#   ① IDF 部分: 越罕见的词权重越高。
#      "运费"在很多问题里出现 → 区分度低；"关税"只在一小撮问题里出现 → 区分度高。
#   ② 词频饱和 (k1): 一个词出现 100 次并不比出现 10 次相关 10 倍。
#      分子分母的 f(q_i,D) 让分数随词频增长但逐渐饱和，避免"堆关键词"骗分。
#   ③ 长度归一化 (b): 长文档天然更容易包含查询词，必须惩罚。
#      b=1 完全归一到平均长度，b=0 完全不归一。
#
# ═══════════════════════════════════════════════════════════════════
# 为什么还要 softmax 归一化?  —— 本文件最需要理解的一点
# ═══════════════════════════════════════════════════════════════════
#
# BM25 原始分数【没有上界】: 它取决于语料规模、文档长度分布、查询词数量。
# 同一个查询，在 2000 条语料库里最高分可能是 3.7，在 20 万条里可能是 28。
#
# 这意味着 "分数 >= 5 就算匹配" 这种阈值【无法跨语料复用】——
# 换一批数据就得重新调参，而且没人知道该调多少。
#
# softmax 把任意量纲的分数压成概率分布(和为 1)，阈值才具备可解释性:
#   "最高分 0.85" = "模型有 85% 的把握这句话就是在问同一个问题"
#
# ⚠️ 代价: softmax 对分数差异很敏感。语料库大、问题措辞多样时，
#    最高概率往往远低于 0.85(实际日志里常见 0.07~0.34)，结果绝大多数
#    问题都会落到 RAG 链路。这对【准确性优先】的客服场景是合理的保守选择:
#    宁可慢一点走 RAG，也不要拿一个勉强匹配的答案糊弄用户。

import numpy as np
from rank_bm25 import BM25Okapi

from base.logger import logger
from mysql_qa.utils.preprocess import preprocess_text_multilang


class BM25Search:
    """FAQ 库的 BM25 检索器 —— 负责"这个问题在库里吗"的判断。"""

    # Redis 缓存键名(集中定义，避免散落在代码各处)
    KEY_ORIGINAL = "qa_original_questions"
    KEY_TOKENIZED = "qa_tokenized_questions"
    KEY_LANGDIST = "qa_lang_distribution"

    def __init__(self, redis_client, mysql_client):
        """
        :param redis_client: RedisClient 实例 —— 答案缓存 + 问题库缓存
        :param mysql_client: MySQLClient 实例 —— 问题与答案的权威来源
        """
        self.logger = logger
        self.redis_client = redis_client
        self.mysql_client = mysql_client

        self.bm25 = None                      # BM25Okapi 模型
        self.questions = None                 # 分词后的问题列表(建索引用)
        self.original_questions = None        # 原始问题列表(回查答案用)
        self._lang_distribution = None        # 语言分布(判断某语言有没有数据)

        self._load_data()

    # ═══════════ 数据加载与索引构建 ═══════════
    def _load_data(self):
        """
        加载问题库并构建 BM25 索引。

        三级来源，优先级从快到慢:
          1. Redis 缓存(问题列表 + 分词结果 + 语言分布)
          2. MySQL 全表(缓存未命中时)
          3. 两者都空 → 警告并返回(不崩，让上层决定怎么处理)

        为什么要缓存分词结果?
          jieba 给 2000 条问题分词要几十秒。每次启动都重切一遍纯属浪费，
          所以把分词结果一起缓存下来(比缓存原始问题更有价值)。
        """
        # 1. 先试缓存
        self.original_questions = self.redis_client.get_data(self.KEY_ORIGINAL)
        tokenized_questions = self.redis_client.get_data(self.KEY_TOKENIZED)
        self._lang_distribution = self.redis_client.get_data(self.KEY_LANGDIST)

        # 2. 缓存不完整 → 回源 MySQL
        if not self.original_questions or not tokenized_questions:
            self.logger.info("FAQ 缓存未命中，从 MySQL 加载")
            rows = self.mysql_client.fetch_questions()   # [(问题1,), (问题2,), ...]

            if not rows:
                self.logger.warning("未从 MySQL 加载到任何问题 —— FAQ 表是空的吗?"
                                    "(先运行 scripts/import_data.py 导入数据)")
                return

            # 3. 拆元组 + 分词 + 统计语言分布(一次遍历同时得到两个结果)
            self.original_questions = [r[0] for r in rows]
            tokenized_questions = []
            lang_dist = {}
            for q in self.original_questions:
                tokens, lang = preprocess_text_multilang(q)
                tokenized_questions.append(tokens)
                lang_dist[lang] = lang_dist.get(lang, 0) + 1

            self._lang_distribution = lang_dist
            self.logger.info(f"FAQ 库语言分布: {lang_dist}")

            # 4. 回填缓存
            self.redis_client.set_data(self.KEY_ORIGINAL, self.original_questions,
                                       ttl=self.redis_client.faq_ttl)
            self.redis_client.set_data(self.KEY_TOKENIZED, tokenized_questions,
                                       ttl=self.redis_client.faq_ttl)
            self.redis_client.set_data(self.KEY_LANGDIST, lang_dist,
                                       ttl=self.redis_client.faq_ttl)

        # 5. 构建 BM25 索引
        if tokenized_questions:
            self.questions = tokenized_questions
            self.bm25 = BM25Okapi(self.questions)
            self.logger.info(f"BM25 索引构建完成，共 {len(self.questions)} 条问题")
        else:
            self.logger.warning("分词结果为空，BM25 索引未构建")

    def rebuild_index(self) -> int:
        """
        强制重建索引(FAQ 数据更新后调用)。
        先清缓存再走一遍 _load_data，保证拿到的是最新数据。
        """
        for key in (self.KEY_ORIGINAL, self.KEY_TOKENIZED, self.KEY_LANGDIST):
            self.redis_client.delete(key)
        self._load_data()
        return len(self.questions) if self.questions else 0

    # ═══════════ 分数归一化 ═══════════
    @staticmethod
    def _softmax(scores: np.ndarray) -> np.ndarray:
        """
        把 BM25 原始分数转成概率分布(和为 1)。

        减最大值是数值稳定性处理: exp(28) 会溢出成 inf，exp(28-28)=1 则不会。
        这个技巧叫"log-sum-exp 稳定化"，是 softmax 实现的标准写法。
        """
        exp_scores = np.exp(scores - np.max(scores))
        total = np.sum(exp_scores)
        return exp_scores / total if total > 0 else exp_scores

    # ═══════════ 语言可用性判断 ═══════════
    def _has_lang_faq(self, lang: str, min_ratio: float = 0.05) -> bool:
        """
        判断 FAQ 库里该语言的数据是否够用。

        为什么需要: 如果库里 99% 是中文问题，来了个英文查询，
        BM25 会拿中文词袋去匹配 —— 分数必然极低，就算勉强过阈值，
        匹配到的也是无关的中文问题。不如直接判定"这语言没数据"，
        让上层走 RAG(它的 BGE-M3 支持跨语言语义检索)。

        :param min_ratio: 该语言样本占比低于此值则视为"没有可用数据"
        """
        if not self._lang_distribution:
            return lang == 'zh'        # 没有分布信息时只信中文
        total = sum(self._lang_distribution.values()) or 1
        ratio = self._lang_distribution.get(lang, 0) / total
        if ratio <= min_ratio:
            self.logger.info(f"FAQ 库中 {lang} 语言占比 {ratio:.1%}，数据不足")
            return False
        return True

    # ═══════════ 核心检索 ═══════════
    def search(self, query: str, threshold: float = None) -> tuple:
        """
        检索最相似的问题并返回对应答案。

        四层处理，按成本从低到高:
          ① 入参校验           ~0ms   空查询直接拒
          ② Redis 答案缓存     ~1ms   完全相同的问法直接返回
          ③ 语言分流           ~0ms   没有对应语言的 FAQ 就别浪费 BM25 计算
          ④ BM25 + softmax     ~10ms  归一化后与阈值比较

        :param threshold: 相似度阈值(softmax 概率)。None 则用配置值(默认 0.85)
        :return: (答案, need_rag)
                 命中 → ("答案文本", False)
                 未命中 → (None, True)   ← 上层据此决定是否走 RAG
        """
        if threshold is None:
            threshold = _default_threshold()

        # ① 入参校验
        if not query or not isinstance(query, str):
            self.logger.error("无效查询: 为空或非字符串")
            return None, True

        if self.bm25 is None:
            self.logger.warning("BM25 索引未构建(FAQ 库为空?)，直接走 RAG")
            return None, True

        # ② Redis 答案缓存 —— 相同问法直接命中，不进 BM25
        cached = self.redis_client.get_answer(query)
        if cached:
            return cached, False

        try:
            # ③ 分词 + 语言分流(必须和建索引时用同一套分词逻辑)
            query_tokens, lang = preprocess_text_multilang(query)
            if not query_tokens:
                return None, True
            if not self._has_lang_faq(lang):
                return None, True

            # ④ BM25 打分
            scores = self.bm25.get_scores(query_tokens)      # 原始分(无上界)
            probs = self._softmax(scores)                    # 归一化成概率
            best_idx = int(probs.argmax())
            best_score = float(probs[best_idx])

            if best_score >= threshold:
                matched_question = self.original_questions[best_idx]
                answer = self.mysql_client.fetch_answer(matched_question)
                if answer:
                    # 回写缓存(带 TTL —— 电商价格会变，缓存必须过期)
                    self.redis_client.set_answer(query, answer)
                    self.logger.info(f"FAQ 命中 | 相似度 {best_score:.3f} "
                                     f"| 匹配问题: {matched_question[:40]}")
                    return answer, False

            self.logger.info(f"FAQ 未命中 | 最高相似度 {best_score:.3f} "
                             f"< 阈值 {threshold:.3f}")
            return None, True

        except Exception as e:
            # 降级: BM25 出问题不该阻断请求，交给 RAG
            self.logger.error(f"BM25 检索异常: {e}")
            return None, True

    # ═══════════ 调试辅助 ═══════════
    def explain(self, query: str, top_n: int = 5) -> list:
        """
        检索详情 —— 排查"为什么这个问题没命中"时用。
        直接看归一化前后的分数和 Top-N 候选，比翻日志直观。
        """
        if self.bm25 is None:
            return []
        tokens, lang = preprocess_text_multilang(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        probs = self._softmax(scores)
        order = np.argsort(probs)[::-1][:top_n]

        return [{
            "rank": i + 1,
            "question": self.original_questions[idx],
            "raw_score": round(float(scores[idx]), 4),
            "probability": round(float(probs[idx]), 4),
            "tokens_overlap": sorted(set(tokens) & set(self.questions[idx]),
                                     key=len, reverse=True),
            "lang": lang,
        } for i, idx in enumerate(order)]


def _default_threshold() -> float:
    """延迟读取配置 —— 避免模块导入时就依赖 Config 实例"""
    from base.config import config
    return config.BM25_THRESHOLD


if __name__ == '__main__':
    # 自测: python -m mysql_qa.retrieval.bm25_search
    # 前提: MySQL + Redis 已启动，且 FAQ 表已有数据
    from mysql_qa.cache.redis_client import RedisClient
    from mysql_qa.db.mysql_client import MySQLClient

    redis_client = RedisClient()
    mysql_client = MySQLClient()
    try:
        searcher = BM25Search(redis_client, mysql_client)
        print("=" * 72)
        print(f"BM25 检索自测 (索引规模: {len(searcher.questions or [])} 条)")
        print("=" * 72)

        for q in ["发到美国运费多少", "寄到德国要交关税吗",
                  "How much is shipping to the US?", "量子纠缠是什么"]:
            print(f"\n查询: {q}")
            for row in searcher.explain(q, top_n=3):
                print(f"  #{row['rank']} 概率 {row['probability']:.4f} "
                      f"(原始分 {row['raw_score']:.3f})  {row['question'][:40]}")
                print(f"      命中的词: {row['tokens_overlap']}")

            answer, need_rag = searcher.search(q)
            print(f"  → {('命中: ' + answer[:40]) if answer else '未命中，需走 RAG'}")
    finally:
        mysql_client.close()
        redis_client.close()
