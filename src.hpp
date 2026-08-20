#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();

    // Move Q to SRAM (each round has a fresh query in HBM)
    gpu_sim.MoveMatrixToSharedMem(current_query);

    // Move K[0..i] to SRAM (skip if already in SRAM from a prior round)
    std::vector<Matrix *> k_ptrs;
    k_ptrs.reserve(i + 1);
    for (size_t j = 0; j <= i; ++j) {
      if (keys[j]->GetPosition() != kInSharedMemory) {
        gpu_sim.MoveMatrixToSharedMem(keys[j]);
      }
      k_ptrs.push_back(keys[j]);
    }

    // Move V[0..i] to SRAM (skip if already in SRAM from a prior round)
    std::vector<Matrix *> v_ptrs;
    v_ptrs.reserve(i + 1);
    for (size_t j = 0; j <= i; ++j) {
      if (values[j]->GetPosition() != kInSharedMemory) {
        gpu_sim.MoveMatrixToSharedMem(values[j]);
      }
      v_ptrs.push_back(values[j]);
    }

    // Concatenate K[0..i] into k_all (shape [i+1, d])
    Matrix *k_all = matrix_memory_allocator.Allocate("k_all_" + std::to_string(i));
    if (i == 0) {
      gpu_sim.Copy(k_ptrs[0], k_all, kInSharedMemory);
    } else {
      gpu_sim.Concat(k_ptrs[0], k_ptrs[1], k_all, 0, kInSharedMemory);
      for (size_t j = 2; j <= i; ++j) {
        Matrix *temp = matrix_memory_allocator.Allocate("k_temp_" + std::to_string(i) + "_" + std::to_string(j));
        gpu_sim.Concat(k_all, k_ptrs[j], temp, 0, kInSharedMemory);
        gpu_sim.ReleaseMatrix(k_all);
        k_all = temp;
      }
    }

    // Concatenate V[0..i] into v_all (shape [i+1, d])
    Matrix *v_all = matrix_memory_allocator.Allocate("v_all_" + std::to_string(i));
    if (i == 0) {
      gpu_sim.Copy(v_ptrs[0], v_all, kInSharedMemory);
    } else {
      gpu_sim.Concat(v_ptrs[0], v_ptrs[1], v_all, 0, kInSharedMemory);
      for (size_t j = 2; j <= i; ++j) {
        Matrix *temp = matrix_memory_allocator.Allocate("v_temp_" + std::to_string(i) + "_" + std::to_string(j));
        gpu_sim.Concat(v_all, v_ptrs[j], temp, 0, kInSharedMemory);
        gpu_sim.ReleaseMatrix(v_all);
        v_all = temp;
      }
    }

    // Transpose k_all: [i+1, d] -> [d, i+1]
    gpu_sim.Transpose(k_all, kInSharedMemory);

    // scores = Q @ k_all  -> [i+1, i+1]
    Matrix *scores = matrix_memory_allocator.Allocate("scores_" + std::to_string(i));
    gpu_sim.MatMul(current_query, k_all, scores);
    gpu_sim.ReleaseMatrix(k_all);

    // exp_scores = MatExp(scores)
    Matrix *exp_scores = matrix_memory_allocator.Allocate("exp_scores_" + std::to_string(i));
    gpu_sim.MatExp(scores, exp_scores);

    // Softmax row by row
    std::vector<Matrix *> softmax_rows;
    softmax_rows.reserve(i + 1);
    for (size_t row = 0; row <= i; ++row) {
      Matrix *row_mat = matrix_memory_allocator.Allocate("row_" + std::to_string(i) + "_" + std::to_string(row));
      gpu_sim.GetRow(exp_scores, row, row_mat, kInSharedMemory);

      Matrix *row_sum_mat = matrix_memory_allocator.Allocate("row_sum_" + std::to_string(i) + "_" + std::to_string(row));
      gpu_sim.Sum(row_mat, row_sum_mat);

      Matrix *softmax_row = matrix_memory_allocator.Allocate("softmax_row_" + std::to_string(i) + "_" + std::to_string(row));
      gpu_sim.MatDiv(row_mat, row_sum_mat, softmax_row);

      softmax_rows.push_back(softmax_row);

      gpu_sim.ReleaseMatrix(row_mat);
      gpu_sim.ReleaseMatrix(row_sum_mat);
    }

    // Concatenate softmax rows into softmax_result (shape [i+1, i+1])
    Matrix *softmax_result = matrix_memory_allocator.Allocate("softmax_result_" + std::to_string(i));
    if (i == 0) {
      gpu_sim.Copy(softmax_rows[0], softmax_result, kInSharedMemory);
    } else {
      gpu_sim.Concat(softmax_rows[0], softmax_rows[1], softmax_result, 0, kInSharedMemory);
      for (size_t j = 2; j <= i; ++j) {
        Matrix *temp = matrix_memory_allocator.Allocate("softmax_temp_" + std::to_string(i) + "_" + std::to_string(j));
        gpu_sim.Concat(softmax_result, softmax_rows[j], temp, 0, kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax_result);
        softmax_result = temp;
      }
    }

    for (auto *row : softmax_rows) {
      gpu_sim.ReleaseMatrix(row);
    }

    // answer = softmax_result @ v_all  -> [i+1, d]
    Matrix *answer_mat = matrix_memory_allocator.Allocate("answer_" + std::to_string(i));
    gpu_sim.MatMul(softmax_result, v_all, answer_mat);

    // Release intermediates
    gpu_sim.ReleaseMatrix(softmax_result);
    gpu_sim.ReleaseMatrix(v_all);
    gpu_sim.ReleaseMatrix(exp_scores);
    gpu_sim.ReleaseMatrix(scores);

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
