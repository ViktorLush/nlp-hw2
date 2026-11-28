"""One real NLLB forward pass. Synthetic tests keep using FakeTranslator."""

from src.translation import NLLB_REVISION, NLLBTranslator, valid_translation


def test_pinned_nllb_translates_sentence_and_aspect():
    translator = NLLBTranslator()
    assert translator.revision == NLLB_REVISION
    sentence = translator.translate("хорошая еда", "rus", "eng")
    aspect = translator.translate("еда", "rus", "eng")
    assert valid_translation("хорошая еда", sentence)
    assert valid_translation("еда", aspect)
    assert translator.provenance()["revision"] == NLLB_REVISION
