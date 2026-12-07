#pragma once
/*
 * Thin coarse-grained SparklesBackend & BackendFactory adapter for the bespoke
 * thinkingmachines/Inkling-2-Mini SM121 CUDA engine.
 */

#include "core/sparkles_backend.h"
#include "core/sparkles_registry.h"

#include <memory>

struct Inkling2Engine;

namespace sparkles {

std::unique_ptr<SparklesBackend> make_inkling2_backend(Inkling2Engine* eng, bool owns_engine = true);
std::unique_ptr<BackendFactory>  make_inkling2_backend_factory();

} /* namespace sparkles */
