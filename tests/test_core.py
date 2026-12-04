from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from aimed.core import (
    extract_field,
    forced_target_mean_logp,
    generate,
    mask_candidate_mentions,
    prompt_text,
    response_view,
    valid_output,
)
from aimed.objectives import (
    advantage_coupling_weights,
    group_advantages,
    signed_grpo_loss,
    trust_region_violation,
)


class CoreTests(unittest.TestCase):
    def test_student_prompt_does_not_expose_gold_target(self) -> None:
        row = {"text": "Wonderful service.", "gold_target": "the delivery company"}
        self.assertNotIn("the delivery company", prompt_text(row))
        self.assertIn(
            "the delivery company",
            prompt_text(row, privileged_target="the delivery company"),
        )

    def test_four_field_schema_and_masking(self) -> None:
        output = (
            "TARGET: the delivery company\n"
            "AUDIENCE_READING: the delivery company handled the parcel badly\n"
            "BITE: praise mocks the delivery company\n"
            "CLUES: damaged parcel"
        )
        self.assertTrue(valid_output(output))
        self.assertEqual(extract_field(output, "TARGET"), "the delivery company")
        masked = mask_candidate_mentions(
            output,
            ["the delivery company", "the parcel"],
        )
        self.assertNotIn("delivery company", masked.lower())
        self.assertNotIn("TARGET:", masked)

    def test_malformed_rollouts_are_rejected(self) -> None:
        for target in ("TARGET:", "TARGET:   ", "TARGET: seller\nTARGET: product"):
            output = target + "\nAUDIENCE_READING: slow refund\nBITE: delay\nCLUES: receipt"
            self.assertFalse(valid_output(output))

    def test_default_rollout_samples_the_scored_policy(self) -> None:
        from aimed.train_aimed import parse_args
        cli = ["train", "--student-model", "s", "--teacher-model", "t", "--scorer-model", "q",
               "--train-tsv", "x", "--candidate-annotations", "a", "--init-adapter", "i",
               "--image-root", ".", "--output-dir", "."]
        with patch("sys.argv", cli):
            args = parse_args()
        model, processor = Mock(), Mock()
        model.generate.return_value = torch.tensor([[1, 2]])
        with patch("aimed.core.prepare_inputs", return_value=({}, 1)), patch(
            "aimed.core.model_device", return_value=torch.device("cpu")
        ):
            generate(model, processor, {}, None, max_new_tokens=1, do_sample=True,
                     temperature=args.rollout_temperature, top_p=args.top_p)
        kwargs = model.generate.call_args.kwargs
        self.assertEqual((kwargs["temperature"], kwargs["top_p"], kwargs["top_k"],
                          kwargs["repetition_penalty"]), (1.0, 1.0, 0, 1.0))

    def test_teacher_and_student_replay_exact_sampled_ids(self) -> None:
        tokens = torch.tensor([9, 8, 2])
        def prepare(processor, row, path, *, privileged_target):
            ids = torch.tensor([[3, 4, 5]] if privileged_target else [[4, 5]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                    "mm_token_type_ids": torch.zeros_like(ids)}, ids.shape[1]

        def model(input_ids, attention_mask, mm_token_type_ids, **kwargs):
            self.assertEqual(input_ids.shape, attention_mask.shape)
            self.assertEqual(input_ids.shape, mm_token_type_ids.shape)
            torch.testing.assert_close(input_ids[0, -3:], tokens)
            # Make each logit identify the preceding input token.
            return SimpleNamespace(logits=input_ids.unsqueeze(-1).float())

        with patch("aimed.core.prepare_inputs", side_effect=prepare), patch(
            "aimed.core.model_device", return_value=torch.device("cpu")
        ):
            for target in ("", "seller"):
                logits, labels = response_view(model, None, {}, None, tokens,
                                               privileged_target=target)
                torch.testing.assert_close(labels, tokens)
                self.assertEqual(logits.flatten().tolist(), [5, 9, 8])

    def test_forced_target_scores_only_candidate_tokens(self) -> None:
        tokenizer = SimpleNamespace(encode=lambda text, **kw: {"TARGET:": [0], " seller": [1]}[text])
        logits = torch.tensor([[-10., 10.], [-1., 1.]])
        with patch("aimed.core.response_view", return_value=(logits, torch.tensor([0, 1]))) as replay:
            score = forced_target_mean_logp(None, SimpleNamespace(tokenizer=tokenizer), {}, None, "seller")
        torch.testing.assert_close(replay.call_args.args[-1], torch.tensor([0, 1]))
        torch.testing.assert_close(score, logits[1].log_softmax(0)[1])

    def test_shared_advantages_drive_both_losses(self) -> None:
        rewards = torch.tensor([1.0, 3.0, 2.0])
        advantages = group_advantages(rewards)
        self.assertAlmostEqual(float(advantages.mean()), 0.0, places=5)
        weights = advantage_coupling_weights(advantages, 1.0)
        self.assertEqual(int(torch.argmax(weights)), int(torch.argmax(advantages)))
        logp = torch.tensor([-1.0, -2.0], requires_grad=True)
        loss = signed_grpo_loss(
            logp,
            logp.detach(),
            advantages[1],
            0.2,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(logp.grad).all())

    def test_trust_region_only_protects_base_correct_rows(self) -> None:
        base_correct = torch.tensor([0.7, 0.2, 0.1])
        current = torch.tensor([0.5, 0.3, 0.2], requires_grad=True)
        violation, info = trust_region_violation(
            current,
            base_correct,
            gold_index=0,
            kappa=0.5,
        )
        self.assertEqual(info["base_correct"], 1.0)
        self.assertGreaterEqual(float(violation.detach()), 0.0)
        base_wrong = torch.tensor([0.2, 0.7, 0.1])
        violation, info = trust_region_violation(
            current,
            base_wrong,
            gold_index=0,
            kappa=0.5,
        )
        self.assertEqual(info["base_correct"], 0.0)
        self.assertEqual(float(violation.detach()), 0.0)


if __name__ == "__main__":
    unittest.main()
