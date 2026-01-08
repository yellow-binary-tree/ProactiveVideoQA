from . import (
    llava_ov,
    internvl_2d5,
    openai_api
)


def load_model(model_type, *args,  **kwargs):
    if model_type == "llava_ov":
        return llava_ov.load_model(*args, **kwargs)
    if model_type == "internvl_2d5":
        return internvl_2d5.load_model(*args, **kwargs)
    if model_type == "openai_api":
        return openai_api.load_model(*args, **kwargs)
    raise NotImplementedError(f"Model {model_type} not implemented")


def inference(model_type, *args, **kwargs):
    if model_type == "llava_ov":
        return llava_ov.inference(*args, **kwargs)
    if model_type == "internvl_2d5":
        return internvl_2d5.inference(*args, **kwargs)
    if model_type == "openai_api":
        return openai_api.inference(*args, **kwargs)
    raise NotImplementedError(f"Model {model_type} not implemented")
