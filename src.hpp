#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());

  // Maintain concatenated K^T and V in SRAM across rounds to avoid
  // re-concatenating from scratch each iteration.
  // k_all_transposed: [d, i+1] after round i
  // v_all: [i+1, d] after round i
  Matrix *k_all_transposed = nullptr;
  Matrix *v_all = nullptr;

  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();

    // Queue all IO moves first to maximize IO/calculation parallelism.
    gpu_sim.MoveMatrixToSharedMem(current_query);
    gpu_sim.MoveMatrixToSharedMem(keys[i]);
    gpu_sim.MoveMatrixToSharedMem(values[i]);

    // --- Build k_all_transposed incrementally ---
    // Copy K[i] and transpose it: [1, d] -> [d, 1]
    Matrix *k_transposed = matrix_memory_allocator.Allocate("k_transposed");
    gpu_sim.Copy(keys[i], k_transposed, kInSharedMemory);
    gpu_sim.Transpose(k_transposed, kInSharedMemory);

    if (k_all_transposed == nullptr) {
      // First round: k_all_transposed = K[0]^T
      k_all_transposed = k_transposed;
    } else {
      // Append K[i]^T along columns: [d, i] + [d, 1] -> [d, i+1]
      Matrix *new_k_all =
          matrix_memory_allocator.Allocate("k_all_transposed");
      gpu_sim.Concat(k_all_transposed, k_transposed, new_k_all, 1,
                     kInSharedMemory);
      gpu_sim.ReleaseMatrix(k_all_transposed);
      gpu_sim.ReleaseMatrix(k_transposed);
      k_all_transposed = new_k_all;
    }

    // --- Build v_all incrementally ---
    if (v_all == nullptr) {
      // First round: v_all = V[0]
      v_all = matrix_memory_allocator.Allocate("v_all");
      gpu_sim.Copy(values[i], v_all, kInSharedMemory);
    } else {
      // Append V[i] along rows: [i, d] + [1, d] -> [i+1, d]
      Matrix *new_v_all = matrix_memory_allocator.Allocate("v_all");
      gpu_sim.Concat(v_all, values[i], new_v_all, 0, kInSharedMemory);
      gpu_sim.ReleaseMatrix(v_all);
      v_all = new_v_all;
    }

    // --- Attention computation ---
    // scores = Q @ k_all_transposed  -> [i+1, i+1]
    Matrix *scores = matrix_memory_allocator.Allocate("scores");
    gpu_sim.MatMul(current_query, k_all_transposed, scores);

    // exp_scores = MatExp(scores)
    Matrix *exp_scores = matrix_memory_allocator.Allocate("exp_scores");
    gpu_sim.MatExp(scores, exp_scores);
    gpu_sim.ReleaseMatrix(scores);

    // Softmax row by row
    std::vector<Matrix *> softmax_rows;
    softmax_rows.reserve(i + 1);
    for (size_t row = 0; row <= i; ++row) {
      Matrix *row_mat = matrix_memory_allocator.Allocate("row");
      gpu_sim.GetRow(exp_scores, row, row_mat, kInSharedMemory);

      Matrix *row_sum_mat = matrix_memory_allocator.Allocate("row_sum");
      gpu_sim.Sum(row_mat, row_sum_mat);

      Matrix *softmax_row = matrix_memory_allocator.Allocate("softmax_row");
      gpu_sim.MatDiv(row_mat, row_sum_mat, softmax_row);

      softmax_rows.push_back(softmax_row);

      gpu_sim.ReleaseMatrix(row_mat);
      gpu_sim.ReleaseMatrix(row_sum_mat);
    }
    gpu_sim.ReleaseMatrix(exp_scores);

    // Concatenate softmax rows into softmax_result (shape [i+1, i+1])
    Matrix *softmax_result = matrix_memory_allocator.Allocate("softmax_result");
    if (i == 0) {
      gpu_sim.Copy(softmax_rows[0], softmax_result, kInSharedMemory);
    } else {
      gpu_sim.Concat(softmax_rows[0], softmax_rows[1], softmax_result, 0,
                     kInSharedMemory);
      for (size_t j = 2; j <= i; ++j) {
        Matrix *temp = matrix_memory_allocator.Allocate("softmax_temp");
        gpu_sim.Concat(softmax_result, softmax_rows[j], temp, 0,
                       kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax_result);
        softmax_result = temp;
      }
    }

    for (auto *row : softmax_rows) {
      gpu_sim.ReleaseMatrix(row);
    }

    // answer = softmax_result @ v_all  -> [i+1, d]
    Matrix *answer_mat = matrix_memory_allocator.Allocate("answer");
    gpu_sim.MatMul(softmax_result, v_all, answer_mat);

    // Release intermediates
    gpu_sim.ReleaseMatrix(softmax_result);

    // Move answer to HBM (required before CommitAnswer)
    gpu_sim.MoveMatrixToGpuHbm(answer_mat);

    // Execute all queued instructions
    gpu_sim.Run(false, &matrix_memory_allocator);

    // Commit the answer
    rater.CommitAnswer(*answer_mat);
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
