import os

from .runtime import SingleProcessRuntime


def get_evaluator_by_name(eval_type, name, eval_data_path, transform, fabric, batch_size, num_workers):
    assert os.path.exists(eval_data_path), f'Evaluation data not found: {eval_data_path} (see docs/datasets.md)'
    if eval_type == 'verification':
        from .verification_evaluator import VerificationEvaluator
        return VerificationEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_ltcc':
        from .body_ltcc_evaluator import BodyLTCCEvaluator
        return BodyLTCCEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_prcc':
        from .body_prcc_evaluator import BodyPRCCEvaluator
        return BodyPRCCEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers, '')
    elif eval_type == 'body_market_1501':
        from .body_market1501_evaluator import BodyMarket1501Evaluator
        return BodyMarket1501Evaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_msmt17':
        from .body_msmt17_evaluator import BodyMSMT17Evaluator
        return BodyMSMT17Evaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_wb_test':
        from .body_wb_test_evaluator import BodyWebBodyTestEvaluator
        return BodyWebBodyTestEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_celebreid':
        from .body_celebreid_evaluator import BodyCelebReIDEvaluator
        return BodyCelebReIDEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_ccda':
        from .body_ccda_evaluator import BodyCCDAEvaluator
        return BodyCCDAEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_deepchange':
        from .body_deepchange_evaluator import BodyDeepChangeEvaluator
        return BodyDeepChangeEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_ccvid':
        from .body_ccvid_evaluator import BodyCCVIDEvaluator
        return BodyCCVIDEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_ccpg':
        from .body_ccpg_evaluator import BodyCCPGEvaluator
        return BodyCCPGEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_ccvid_video_model':
        from .body_ccvid_video_model_evaluator import BodyCCVIDVideoModelEvaluator
        return BodyCCVIDVideoModelEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'body_ccpg_video_model':
        from .body_ccpg_video_model_evaluator import BodyCCPGVideoModelEvaluator
        return BodyCCPGVideoModelEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    raise ValueError(f'Unknown evaluation type: {eval_type}')
