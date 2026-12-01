"""Тесты генерации ответа: проверки опоры на текст закона, отказы, порог поиска (без запуска Ollama)."""

import json

import pytest

from src.generation import (
    REFUSAL,
    SYSTEM_PROMPT,
    STATUS_ANSWERED,
    STATUS_NO_CONTEXT,
    STATUS_REFUSED,
    STATUS_UNVERIFIED,
    GroundedAnswerer,
    OllamaClient,
    OllamaError,
    Passage,
    answer_sentences,
    best_quotes,
    build_messages,
    cited_passages,
    drop_invalid_citations,
    extract_citations,
    focus_passages,
    is_malformed,
    is_refusal,
    is_too_short,
    law_units,
    load_generation_params,
    sentence_support,
    strip_citations,
    system_prompt,
    tidy_answer,
    unsupported_numbers,
)
from src.nli import entailment_scorer, load_entailment_scorer

PASSAGES = [
    Passage(
        id="ctx_0001_fix_000",
        text="Закон вступает в действие с 1 июля 2023 года. Срок аренды земельного участка — до 49 лет.",
        law="Земельный кодекс РК", articles="ст. 12", score=0.98,
    ),
    Passage(id="ctx_0002_fix_003", text="Хранитель обязан изменить способ и место хранения вещи.", law="ГК РК", score=0.4),
]


class FakeClient:
    """Возвращает заданный ответ и запоминает сообщения."""

    def __init__(self, text: str):
        self.text = text
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return {"text": self.text, "prompt_tokens": 10, "completion_tokens": 5, "latency_s": 0.1, "cached": False}


class SequenceClient:
    """Возвращает ответы по очереди и запоминает сообщения."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []

    def chat(self, messages):
        self.calls.append(list(messages))
        return {"text": self.texts[len(self.calls) - 1], "prompt_tokens": 10, "completion_tokens": 5, "latency_s": 0.5, "cached": False}


class TestFocusPassages:
    ARTICLE = (
        "Статья 17. Дееспособность граждан\n"
        "1. Гражданская дееспособность возникает в полном объеме с наступлением совершеннолетия.\n"
        "2. Гражданин, вступивший в брак до восемнадцати лет, приобретает дееспособность в полном объеме.\n"
        "3. Все граждане имеют равную дееспособность, если иное не установлено законами."
    )

    @staticmethod
    def scorer(query, units):
        return [float("совершеннолет" in u) + 0.5 * float("брак" in u) for u in units]

    def test_best_units_first_with_parent_metadata(self):
        parent = Passage(id="gk_17_fix_000", text="обрезанный фрагмент", law="ГК РК", articles="ст. 17", score=0.91,
                         chunk_ids=["gk_17_fix_000", "gk_17_fix_001"])
        result = focus_passages("С какого возраста дееспособен?", [parent], self.scorer, k=2, texts=[self.ARTICLE])
        assert [p.text[:2] for p in result] == ["1.", "2."]
        assert all(p.label == "ГК РК, ст. 17" and p.score == 0.91 for p in result)
        assert result[0].ids == ["gk_17_fix_000", "gk_17_fix_001"]

    def test_same_article_twice_gives_units_once(self):
        a = Passage(id="a", text=self.ARTICLE, law="ГК РК", score=0.9)
        b = Passage(id="b", text=self.ARTICLE, law="ГК РК", score=0.8)
        result = focus_passages("вопрос", [a, b], self.scorer, k=10)
        assert len(result) == 3 and len({p.text for p in result}) == 3

    def test_without_units_passages_are_kept(self):
        short = Passage(id="x", text="Статья 1. Заголовок", score=0.5)
        assert focus_passages("вопрос", [short], self.scorer) == [short]


class TestPromptStyles:
    def test_default_prompt_is_unchanged(self):
        assert system_prompt("rus", 3) == SYSTEM_PROMPT["rus"].format(refusal=REFUSAL["rus"], n=3)

    def test_extractive_replaces_rule_3_only(self):
        default, extractive = system_prompt("rus", 3), system_prompt("rus", 3, "extractive")
        assert "почти дословно" in extractive and "почти дословно" not in default
        assert extractive.count("\n") == default.count("\n")
        assert "от 1 до 3" in extractive and REFUSAL["rus"] in extractive

    def test_extractive_falls_back_for_kazakh(self):
        assert system_prompt("kaz", 2, "extractive") == system_prompt("kaz", 2)

    def test_unknown_style_is_rejected(self):
        with pytest.raises(ValueError):
            GroundedAnswerer(FakeClient(""), prompt="creative")

    def test_answerer_sends_chosen_prompt(self):
        client = FakeClient("Срок аренды земельного участка — до 49 лет [1].")
        GroundedAnswerer(client, min_answer_relevance=None, prompt="extractive").answer("Срок аренды?", PASSAGES)
        assert "почти дословно" in client.calls[0][0]["content"]


class TestTidyAnswer:
    def test_paragraph_number_before_citation_is_removed(self):
        assert tidy_answer("2 [1] Основной отпуск — 24 календарных дня.", PASSAGES) == "Основной отпуск — 24 календарных дня. [1]"

    def test_copied_passage_label_is_removed(self):
        text = "[1] Земельный кодекс РК, ст. 12 Срок аренды — до 49 лет."
        assert tidy_answer(text, PASSAGES) == "Срок аренды — до 49 лет. [1]"

    def test_number_that_is_part_of_answer_is_kept(self):
        assert tidy_answer("24 [1] календарных дня", PASSAGES) == "24 [1] календарных дня"
        assert tidy_answer("Срок аренды — до 49 лет [1].", PASSAGES) == "Срок аренды — до 49 лет [1]."

    def test_citation_only_answer_is_unchanged(self):
        assert tidy_answer("[1]", PASSAGES) == "[1]"

    def test_article_number_inserted_where_model_put_citation(self):
        # «статье [1]» читается как «статья 1»: номер статьи — из метаданных фрагмента
        assert (tidy_answer("Согласно статье [1] Земельного кодекса, срок аренды — до 49 лет.", PASSAGES)
                == "Согласно статье 12 [1] Земельного кодекса, срок аренды — до 49 лет.")
        assert tidy_answer("в пункте 1 статьи [1] сказано", PASSAGES) == "в пункте 1 статьи 12 [1] сказано"

    def test_article_number_not_inserted_without_single_article(self):
        assert tidy_answer("Согласно статье [2] хранитель обязан.", PASSAGES) == "Согласно статье [2] хранитель обязан."
        two = [Passage(id="x", text="текст", articles="ст. 16, ст. 17")]
        assert tidy_answer("Согласно статье [1] брак расторгается.", two) == "Согласно статье [1] брак расторгается."
        assert tidy_answer("Согласно статье [5] текст.", PASSAGES) == "Согласно статье [5] текст."

    def test_shown_answer_is_tidied_but_checked_as_is(self):
        answerer = GroundedAnswerer(FakeClient("1 [1] Срок аренды земельного участка — до 49 лет."), min_answer_relevance=None)
        result = answerer.answer("Какой срок аренды?", PASSAGES)
        assert result.status == STATUS_ANSWERED
        assert result.text == "Срок аренды земельного участка — до 49 лет. [1]"
        assert result.raw.startswith("1 [1]")


class TestChecks:
    def test_citations(self):
        assert extract_citations("Срок — до 49 лет [1]. См. также [2, 1] и [ 3 ].") == [1, 2, 3]
        assert strip_citations("Срок — до 49 лет [1].") == "Срок — до 49 лет."

    def test_numbers_from_context_are_supported(self):
        context = PASSAGES[0].label + "\n" + PASSAGES[0].text
        assert unsupported_numbers("Аренда — до 49 лет [1], ст. 12.", context) == []

    def test_date_in_words_matches_numeric_date(self):
        context = PASSAGES[0].text
        assert unsupported_numbers("Закон действует с 01.07.2023 [1].", context) == []
        assert unsupported_numbers("Закон действует с 1.07.2023.", context) == []

    def test_invented_number_is_flagged(self):
        assert unsupported_numbers("Аренда — до 99 лет, штраф 50 МРП [1].", PASSAGES[0].text) == ["99", "50"]

    def test_list_numbering_is_not_a_fact(self):
        answer = "Документы:\n1) перечень продуктов [1];\n2. сведения о продуктах;\n- 3) порядок"
        assert unsupported_numbers(answer, "перечень продуктов, сведения") == []
        # Число внутри строки по-прежнему проверяется
        assert unsupported_numbers("Срок — 3) года", "срок") == ["3"]

    def test_nonbreaking_hyphen_and_space(self):
        # В датасете номера пишутся с неразрывным дефисом и узким пробелом: «пункт 1‑1», «№ 221‑VII»
        assert unsupported_numbers("Пункт 1-1, закон № 221-VII.", "пункт 1‑1, закон № 221‑VII") == []

    def test_sentence_support(self):
        context = PASSAGES[0].text
        supported, invented = sentence_support(
            "Срок аренды земельного участка составляет до 49 лет [1]. Продление возможно через нотариуса.", context
        )
        assert supported[1] == 1.0  # связка «составляет» не считается новым сведением
        assert invented[1] < 0.5

    def test_refusal_detection(self):
        assert is_refusal(REFUSAL["rus"])
        assert is_refusal("В найденных фрагментах ответа нет [1].")
        assert not is_refusal("Срок аренды — до 49 лет [1]; иных сроков, кроме этого, ответа нет во фрагменте [2], "
                              "однако статья 12 его устанавливает.")


class TestGroundedAnswerer:
    def test_supported_answer(self):
        client = FakeClient("Срок аренды земельного участка — до 49 лет [1].")
        answer = GroundedAnswerer(client, min_retrieval_score=0.5).answer("Каков срок аренды?", PASSAGES)
        assert answer.status == STATUS_ANSWERED
        assert answer.cited == [1]
        assert answer.text == client.text
        assert answer.usage["prompt_tokens"] == 10

    def test_low_retrieval_score_skips_model(self):
        client = FakeClient("не должен вызываться")
        weak = [Passage(id="x", text="Текст", score=0.1)]
        answer = GroundedAnswerer(client, min_retrieval_score=0.5).answer("Какой штраф за скорость?", weak)
        assert answer.status == STATUS_NO_CONTEXT
        assert answer.text == REFUSAL["rus"]
        assert client.calls == []

    def test_no_threshold_calls_model(self):
        client = FakeClient(REFUSAL["rus"])
        weak = [Passage(id="x", text="Текст", score=0.1)]
        answer = GroundedAnswerer(client, min_retrieval_score=None).answer("Вопрос?", weak)
        assert answer.status == STATUS_REFUSED
        assert len(client.calls) == 1

    def test_invented_number_is_not_shown(self):
        client = FakeClient("Срок аренды земельного участка — до 99 лет [1].")
        answer = GroundedAnswerer(client).answer("Каков срок аренды?", PASSAGES)
        assert answer.status == STATUS_UNVERIFIED
        assert answer.checks["unsupported_numbers"] == ["99"]
        assert "99" not in answer.text

    def test_invented_statement_is_not_shown(self):
        client = FakeClient("Срок аренды до 49 лет [1]. Продлить договор можно через нотариуса онлайн.")
        answer = GroundedAnswerer(client, min_sentence_support=0.6).answer("Каков срок аренды?", PASSAGES)
        assert answer.status == STATUS_UNVERIFIED
        assert "нотариуса" in answer.checks["weakest_sentence"]

    def test_off_topic_answer_is_not_shown(self):
        # Ответ переписан из фрагмента не по теме: все слова есть в законе, но вопрос другой
        client = FakeClient("Хранитель обязан изменить способ и место хранения вещи [2].")
        scorer_calls = []

        def scorer(question, answer):
            scorer_calls.append((question, answer))
            return 0.2

        answer = GroundedAnswerer(client, min_answer_relevance=0.5, relevance_scorer=scorer).answer("Каков срок аренды?", PASSAGES)
        assert answer.status == STATUS_UNVERIFIED
        assert answer.checks["answer_relevance"] == 0.2
        assert answer.checks["min_sentence_support"] == 1.0
        assert scorer_calls == [("Каков срок аренды?", client.text)]

    def test_relevance_check_off_or_given(self):
        raw = "Срок аренды земельного участка — до 49 лет [1]."
        off = GroundedAnswerer(None, min_answer_relevance=None, relevance_scorer=lambda q, a: 0.0)
        assert off.judge("Срок?", raw, PASSAGES).status == STATUS_ANSWERED
        # Готовая оценка из judge(relevance=...) используется без вызова scorer
        given = GroundedAnswerer(None, min_answer_relevance=0.5)
        assert given.judge("Срок?", raw, PASSAGES, relevance=0.9).status == STATUS_ANSWERED
        assert given.judge("Срок?", raw, PASSAGES, relevance=0.1).status == STATUS_UNVERIFIED
        # Без оценки и без scorer проверка пропускается
        assert given.judge("Срок?", raw, PASSAGES).checks["answer_relevance"] is None

    def test_invalid_citation_is_dropped_not_rejected(self):
        # «[7]» при двух фрагментах — номер пункта, а не фрагмента: ссылка убирается, ответ проверяется как обычно
        answer = GroundedAnswerer(FakeClient("Срок аренды до 49 лет [7].")).answer("Срок?", PASSAGES)
        assert answer.status == STATUS_ANSWERED
        assert answer.text == "Срок аренды до 49 лет."
        assert answer.checks["invalid_citations"] == [7]
        assert answer.cited == [1]

    def test_invalid_citation_does_not_hide_unsupported_text(self):
        judge = GroundedAnswerer(None, min_answer_relevance=None)
        assert judge.judge("Срок?", "[6] Срок аренды до 99 лет.", PASSAGES).status == STATUS_UNVERIFIED
        assert judge.judge("Срок?", "[7]", PASSAGES).status == STATUS_UNVERIFIED  # без текста

    @pytest.mark.parametrize("raw,expected", [
        ("[6] Срок аренды до 49 лет [1].", "Срок аренды до 49 лет [1]."),
        ("Срок аренды до 49 лет [1, 5].", "Срок аренды до 49 лет [1]."),
        ("Срок аренды до 49 лет [2; 9] и далее [4].", "Срок аренды до 49 лет [2] и далее."),
        ("Срок аренды до 49 лет [1].", "Срок аренды до 49 лет [1]."),
    ])
    def test_drop_invalid_citations(self, raw, expected):
        assert drop_invalid_citations(raw, 2) == expected

    def test_citation_only_answer_is_not_shown(self):
        # Ответ «[1]» без текста: в нём нет непроверенных предложений, но и ответа нет
        judge = GroundedAnswerer(None, min_answer_relevance=None)
        for raw in ("[1]", "[1] [2]", " [3]. "):
            answer = judge.judge("Срок?", raw, PASSAGES)
            assert answer.status == STATUS_UNVERIFIED, raw
            assert "без текста" in answer.checks["problems"][0]
        # Короткий ответ числом — это ответ
        assert judge.judge("Сколько лет?", "49 [1]", PASSAGES).status == STATUS_ANSWERED

    def test_verify_off_returns_raw(self):
        client = FakeClient("Срок аренды — до 99 лет [1].")
        answer = GroundedAnswerer(client, verify=False).answer("Срок?", PASSAGES)
        assert answer.status == STATUS_ANSWERED
        assert answer.checks["unsupported_numbers"] == ["99"]

    @pytest.mark.parametrize("bad", ["[1]", "Срок аренды до 49 лет [7]."])
    def test_malformed_answer_is_requested_again(self, bad):
        client = SequenceClient(bad, "Срок аренды земельного участка — до 49 лет [1].")
        answer = GroundedAnswerer(client).answer("Каков срок аренды?", PASSAGES)
        assert answer.status == STATUS_ANSWERED
        assert answer.usage["retried"] is True
        assert answer.usage["prompt_tokens"] == 20 and answer.usage["latency_s"] == 1.0
        assert len(client.calls) == 2
        assert client.calls[1][-2] == {"role": "assistant", "content": bad}
        assert "от 1 до 2" in client.calls[1][-1]["content"]

    def test_well_formed_answer_and_refusal_are_not_repeated(self):
        for text in ("Срок аренды земельного участка — до 49 лет [1].", REFUSAL["rus"]):
            client = SequenceClient(text)
            GroundedAnswerer(client).answer("Каков срок аренды?", PASSAGES)
            assert len(client.calls) == 1

    def test_retry_failure_is_not_shown(self):
        client = SequenceClient("[1]", "[9]")
        answer = GroundedAnswerer(client).answer("Каков срок аренды?", PASSAGES)
        assert answer.status == STATUS_UNVERIFIED
        assert len(client.calls) == 2

    def test_short_answer_is_repeated_only_when_enabled(self):
        full = "Срок аренды земельного участка — до 49 лет [1]."
        assert is_too_short("49 [1]") and is_too_short("49 лет [1]") and not is_too_short(full)
        assert not is_too_short(REFUSAL["rus"])
        client = SequenceClient("49 [1]", full)
        answer = GroundedAnswerer(client, retry_short=True).answer("Каков срок аренды?", PASSAGES)
        assert answer.text == full and answer.usage["retried"] is True
        assert "слишком короткий" in client.calls[1][-1]["content"]
        client = SequenceClient("49 [1]")
        GroundedAnswerer(client).answer("Каков срок аренды?", PASSAGES)
        assert len(client.calls) == 1  # пороги Adilet подобраны без повтора

    def test_refusal_is_repeated_only_when_enabled(self):
        client = SequenceClient(REFUSAL["rus"], "Срок аренды земельного участка — до 49 лет [1].")
        answer = GroundedAnswerer(client, retry_refusals=True).answer("Сколько можно арендовать землю?", PASSAGES)
        assert answer.status == STATUS_ANSWERED
        assert REFUSAL["rus"] in client.calls[1][-1]["content"]  # повторить отказ, если ответа правда нет
        client = SequenceClient(REFUSAL["rus"], REFUSAL["rus"])
        assert GroundedAnswerer(client, retry_refusals=True).answer("Сколько?", PASSAGES).status == STATUS_REFUSED
        assert len(client.calls) == 2

    def test_quote_instead_of_refusal(self):
        """При отказе модели — пункты закона, ближайшие к вопросу (по запросу поиска), дословно."""
        seen = []

        def scorer(query, units):
            seen.append(query)
            return [1.0 if "аренды" in u else 0.1 for u in units]

        answerer = GroundedAnswerer(SequenceClient(REFUSAL["rus"]), quote_scorer=scorer, max_quotes=1)
        answer = answerer.answer("Сколько можно арендовать землю?", PASSAGES, search_query="аренда (срок аренды)")
        assert answer.status == STATUS_REFUSED and answer.text == REFUSAL["rus"]
        assert answer.quotes == [{"passage": 1, "text": PASSAGES[0].text, "score": 1.0}]
        assert seen == ["аренда (срок аренды)"]
        assert answer.to_dict()["quotes"] == answer.quotes

    def test_retell_after_refusal(self):
        """Отказ → пересказ лучших пунктов (промпт без отказа); принятый ответ ссылается на пункты пересказа."""
        scorer = lambda query, units: [1.0 if "аренды" in u else 0.1 for u in units]  # noqa: E731
        client = SequenceClient(REFUSAL["rus"], "Срок аренды земельного участка — до 49 лет [1].")
        answerer = GroundedAnswerer(client, min_answer_relevance=None, quote_scorer=scorer, retell_on_failure=1)
        answer = answerer.answer("Сколько можно арендовать землю?", PASSAGES)
        assert answer.status == STATUS_ANSWERED and answer.cited == [1]
        assert answer.checks["fallback"] == "пересказ лучших пунктов статей" and answer.checks["first_raw"] == REFUSAL["rus"]
        assert [p.text for p in answer.passages] == [PASSAGES[0].text]
        system = client.calls[1][0]["content"]
        assert "Пересказывай пункт" in system and REFUSAL["rus"] not in system

    def test_retell_not_accepted_keeps_refusal(self):
        scorer = lambda query, units: [1.0] * len(units)  # noqa: E731
        client = SequenceClient(REFUSAL["rus"], "Хранитель вправе продать вещь за 100 тенге [1].")
        answer = GroundedAnswerer(client, min_answer_relevance=None, quote_scorer=scorer, retell_on_failure=2,
                                  max_quotes=1).answer("Сколько можно арендовать землю?", PASSAGES)
        assert answer.status == STATUS_REFUSED and answer.quotes
        assert answer.checks["retell_raw"].startswith("Хранитель")

    def test_no_retell_when_off_or_answered(self):
        scorer = lambda query, units: [1.0] * len(units)  # noqa: E731
        off = SequenceClient(REFUSAL["rus"])
        GroundedAnswerer(off, quote_scorer=scorer).answer("Срок?", PASSAGES)
        shown = SequenceClient("Срок аренды земельного участка — до 49 лет [1].")
        GroundedAnswerer(shown, min_answer_relevance=None, quote_scorer=scorer, retell_on_failure=2).answer("Срок аренды?", PASSAGES)
        assert len(off.calls) == 1 and len(shown.calls) == 1

    def test_no_quote_for_shown_answer_or_low_retrieval(self):
        def scorer(query, units):
            raise AssertionError("цитата не нужна")

        shown = GroundedAnswerer(SequenceClient("Срок аренды земельного участка — до 49 лет [1]."), quote_scorer=scorer)
        assert shown.answer("Каков срок аренды?", PASSAGES).quotes == []
        gated = GroundedAnswerer(SequenceClient(), min_retrieval_score=0.99, quote_scorer=scorer)
        assert gated.answer("Каков срок аренды?", PASSAGES).status == STATUS_NO_CONTEXT

    def test_entailment_check(self):
        raw = "Срок аренды земельного участка — до 49 лет [1]."
        seen = []

        def scorer(question, answer, passages):
            seen.append([p.id for p in passages])
            return 0.2

        strict = GroundedAnswerer(None, min_answer_relevance=None, min_entailment=0.5, entailment_scorer=scorer)
        answer = strict.judge("Срок?", raw, PASSAGES)
        assert answer.status == STATUS_UNVERIFIED
        assert "не следует" in answer.checks["problems"][0]
        assert answer.checks["entailment"] == 0.2
        assert seen == [[PASSAGES[0].id]]  # оценивается только цитируемый фрагмент
        assert strict.judge("Срок?", raw, PASSAGES, entailment=0.9).status == STATUS_ANSWERED

    def test_entailment_is_off_without_threshold_and_skipped_after_rejection(self):
        calls = []

        def scorer(question, answer, passages):
            calls.append(answer)
            return 0.0

        raw = "Срок аренды земельного участка — до 49 лет [1]."
        off = GroundedAnswerer(None, min_answer_relevance=None, entailment_scorer=scorer)
        assert off.judge("Срок?", raw, PASSAGES).status == STATUS_ANSWERED
        rejected = GroundedAnswerer(None, min_answer_relevance=None, min_entailment=0.5, entailment_scorer=scorer)
        assert rejected.judge("Срок?", "Срок аренды — до 99 лет [1].", PASSAGES).status == STATUS_UNVERIFIED
        assert calls == []


def test_malformed_and_cited_helpers():
    assert is_malformed("[1]", 3) and is_malformed("Текст [4].", 3)
    assert not is_malformed("Текст [3].", 3) and not is_malformed(REFUSAL["rus"], 3)
    assert [p.id for p in cited_passages("Текст [2].", PASSAGES)] == [PASSAGES[1].id]
    assert cited_passages("Текст без ссылки.", PASSAGES) == PASSAGES
    assert answer_sentences("Первое [1].\n1)\nВторое предложение [2].") == ["Первое.", "Второе предложение."]


def test_prompt_states_citation_range():
    system, _ = build_messages("Вопрос?", PASSAGES)
    assert "от 1 до 2" in system["content"]
    assert "[1]" not in system["content"]  # пример «[1]» модель копировала вместо ответа
    kaz, _ = build_messages("Сұрақ?", PASSAGES, "kaz")
    assert "1-ден 2-ге" in kaz["content"]


class FakeNLI:
    def __init__(self, table):
        self.table = table

    def entailment(self, pairs):
        return [self.table[(premise, hypothesis)] for premise, hypothesis in pairs]


def test_law_units_join_subpoints_and_skip_headers():
    text = (
        "Статья 17. Расторжение брака в регистрирующих органах\n"
        "1. Расторжение брака производится при взаимном согласии супругов, не имеющих общих несовершеннолетних детей.\n"
        "2. Брак расторгается по заявлению одного из супругов, если другой супруг:\n"
        "1) признан судом безвестно отсутствующим;\n"
        "2) признан судом недееспособным;\n"
        "Статья 18. Порядок\n"
        "общих"
    )
    units = law_units(text)
    assert units[0].startswith("1. Расторжение брака")
    assert units[1].endswith("2) признан судом недееспособным;") and units[1].count("\n") == 2
    assert len(units) == 2  # заголовки статей и обрывок «общих» не цитируются


def test_best_quotes_takes_top_units_across_passages():
    passages = [Passage(id="a", text="1. Первая норма о сроке аренды земли участка.\n2. Вторая норма о хранении вещей хранителем."),
                Passage(id="b", text="Третья норма о сроке аренды жилых помещений граждан.")]
    quotes = best_quotes("срок аренды", passages, lambda q, units: [len(u) / 100 for u in units], k=2)
    assert [q["text"] for q in quotes] == ["Третья норма о сроке аренды жилых помещений граждан.",
                                          "1. Первая норма о сроке аренды земли участка."]
    assert [q["passage"] for q in quotes] == [2, 1]
    assert all(set(q) == {"passage", "text", "score"} for q in quotes)
    assert best_quotes("срок", [Passage(id="c", text="Статья 5. Заголовок")], lambda q, u: [1.0] * len(u)) == []


def test_entailment_score_is_min_over_sentences_of_max_over_passages():
    a, b = Passage(id="a", text="A"), Passage(id="b", text="B")
    score = entailment_scorer(FakeNLI({
        ("A", "Q? Первое."): 0.9, ("B", "Q? Первое."): 0.1,
        ("A", "Q? Второе."): 0.2, ("B", "Q? Второе."): 0.6,
    }))
    assert score("Q?", "Первое [1].\nВторое [2].", [a, b]) == 0.6
    assert score("Q?", "[1]", [a, b]) == 1.0  # без текста проверять нечего


def test_nli_model_is_not_loaded_without_threshold():
    assert load_entailment_scorer(None) is None


def test_messages_contain_numbered_passages_and_refusal():
    system, user = build_messages("Каков срок аренды?", PASSAGES)
    assert REFUSAL["rus"] in system["content"]
    assert "[1] Земельный кодекс РК, ст. 12\nЗакон вступает" in user["content"]
    assert "[2] ГК РК\n" in user["content"]
    assert user["content"].endswith("Вопрос: Каков срок аренды?")


def test_client_cache(tmp_path, monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        calls.append(json.loads(request.data))
        return FakeResponse({"message": {"content": " Ответ [1]. "}, "prompt_eval_count": 7, "eval_count": 3})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    cache = tmp_path / "llm.jsonl"
    messages = build_messages("Вопрос?", PASSAGES)
    first = OllamaClient(cache_path=str(cache)).chat(messages)
    assert first["text"] == "Ответ [1]." and not first["cached"]
    assert calls[0]["options"]["temperature"] == 0.0
    # Новый клиент читает кэш с диска и не обращается к модели
    second = OllamaClient(cache_path=str(cache)).chat(messages)
    assert second["cached"] and second["text"] == "Ответ [1]."
    assert len(calls) == 1


def test_load_params(tmp_path):
    path = tmp_path / "generation_eval_rus.json"
    assert load_generation_params("rus", path=str(path))["min_retrieval_score"] == 0.5
    path.write_text(json.dumps({"params": {"min_retrieval_score": 0.3, "min_sentence_support": 0.7,
                                           "reranker": "models/r"}}), encoding="utf-8")
    assert load_generation_params("rus", "models/r", path=str(path)) == {
        "min_retrieval_score": 0.3, "min_sentence_support": 0.7, "min_answer_relevance": 0.5, "min_entailment": None}
    # Для другого реранкера шкала оценок другая — проверки в его шкале отключаются
    other = load_generation_params("rus", "other", path=str(path))
    assert other["min_retrieval_score"] is None and other["min_answer_relevance"] is None
    assert other["min_sentence_support"] == 0.7


def test_ollama_client_retries_on_timeout(monkeypatch):
    attempts = []

    class FakeResponse:
        def read(self):
            return json.dumps({"message": {"content": "Ответ [1]."}}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def flaky_urlopen(request, timeout):
        attempts.append(timeout)
        if len(attempts) < 3:
            raise TimeoutError("timed out")
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", flaky_urlopen)
    messages = build_messages("Вопрос?", PASSAGES)
    assert OllamaClient(retries=2).chat(messages)["text"] == "Ответ [1]."
    assert len(attempts) == 3

    attempts.clear()
    with pytest.raises(OllamaError):  # без повторов таймаут сразу превращается в понятную ошибку
        OllamaClient(retries=0).chat(messages)
    assert len(attempts) == 1
