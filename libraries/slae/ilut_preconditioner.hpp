#pragma once

#include "preconditioner_base.hpp"

#include <metamath/linear/fixed_matrix.hpp>
#include <metamath/linear/sparse_matrix.hpp>
#include <metamath/types/traits.hpp>
#include <metamath/utils/operators.hpp>

#include <iostream>
#include <map>
#include <set>
#include <vector>

namespace nonlocal::slae {

template<class T, std::integral I, std::integral J>
class ilut_preconditioner final : public preconditioner_base<T> {
    using typename preconditioner_base<T>::entity_t;
    using typename preconditioner_base<T>::floating_point_t;

    metamath::linear::sparse_matrix<T, I, J> _ilut;
    std::vector<J> _diagonal_shift;

    static constexpr T Epsilon = std::numeric_limits<T>::epsilon();

    static floating_point_t row_norm(const metamath::linear::sparse_matrix<T, I, J>& matrix, const size_t row) {
        floating_point_t norm = 0;
        for (const J shift : matrix.portrait.shifts_range(row))
            norm += metamath::functions::power<2>(matrix.values[shift]);
        return std::sqrt(norm);
    }

    void copy_row(const metamath::linear::sparse_matrix<T, I, J>& matrix, const size_t row) {
        _ilut.portrait.shifts[row + 1] = _ilut.portrait.shifts[row];
        J& shift = _ilut.portrait.shifts[row + 1];

        size_t origin_shift = matrix.portrait.shifts[row];
        const size_t start_col = matrix.portrait.indices[origin_shift];
        for (const size_t col : std::ranges::iota_view{ start_col, row + 1 }) {
            if (matrix.portrait.indices[origin_shift] == col) {
                _ilut.values[shift] = matrix.values[origin_shift];
                ++origin_shift;
            }
            _ilut.portrait.indices[shift] = col;
            ++shift;
        }

        _diagonal_shift[row] = shift - 1;

        const auto cols_range = row == 0 ? matrix.portrait.indices_range(0) : matrix.portrait.indices_range(row - 1);
        auto col_it = cols_range.empty() ? cols_range.end() : std::ranges::upper_bound(cols_range, row);
        while (origin_shift < matrix.portrait.shifts[row + 1] || col_it < cols_range.end()) {
            if (origin_shift < matrix.portrait.shifts[row + 1] && col_it < cols_range.end()) {
                if (*col_it <= matrix.portrait.indices[origin_shift]) {
                    if (*col_it == matrix.portrait.indices[origin_shift]) {
                        _ilut.values[shift] = matrix.values[origin_shift];
                        ++origin_shift;
                    }
                    _ilut.portrait.indices[shift] = *col_it;
                    ++col_it;
                } else {
                    _ilut.portrait.indices[shift] = matrix.portrait.indices[origin_shift];
                    _ilut.values[shift] = matrix.values[origin_shift];
                    ++origin_shift;
                }
            } else if (origin_shift < matrix.portrait.shifts[row + 1]) {
                _ilut.portrait.indices[shift] = matrix.portrait.indices[origin_shift];
                _ilut.values[shift] = matrix.values[origin_shift];
                ++origin_shift;
            } else if (col_it < cols_range.end()) {
                _ilut.portrait.indices[shift] = *col_it;
                ++col_it;
            }
            ++shift;
        }
    }

    void factorize(const size_t row) {
        for (const J sk : std::ranges::iota_view{ _ilut.portrait.shifts[row], _diagonal_shift[row] }) {
            if (std::abs(_ilut.values[sk]) < Epsilon)
                continue;
            const I k = _ilut.portrait.indices[sk];
            _ilut.values[sk] *= _ilut.values[_diagonal_shift[k]];
            for (const J sj : std::ranges::iota_view{ sk + 1, _ilut.portrait.shifts[row + 1] }) {
                if (const I j = _ilut.portrait.indices[sj]; _ilut.portrait.contains(k, j))
                    _ilut.values[sj] -= _ilut.values[sk] * _ilut(k, j);
            }
        }
    }

    void eliminate_zeroes(const size_t row, const T norm) {
        size_t shift_back = 0;
        for (const J s : _ilut.portrait.shifts_range(row)) {
            if (row != _ilut.portrait.indices[s] && std::abs(_ilut.values[s]) < norm) {
                ++shift_back;
            } else {
                _ilut.portrait.indices[s - shift_back] = _ilut.portrait.indices[s];
                _ilut.values[s - shift_back] = _ilut.values[s];
            }
        }
        _ilut.portrait.shifts[row + 1] -= shift_back;
    }

    void sort_by_values(const size_t row, const J p) {
        const J begin = _ilut.portrait.shifts[row];
        const J end = _ilut.portrait.shifts[row + 1];
        auto values = std::ranges::subrange{ std::next(_ilut.values.begin(), begin), std::next(_ilut.values.begin(), end) };
        auto indices = std::ranges::subrange{ std::next(_ilut.portrait.indices.begin(), begin),
                                              std::next(_ilut.portrait.indices.begin(), end) };
        auto values_indices = std::ranges::views::zip(values, indices);
        std::ranges::nth_element(values_indices, std::next(values_indices.begin(), p - 1), [](const auto& lhs, const auto& rhs) {
            return std::abs(std::get<0>(lhs)) > std::abs(std::get<0>(rhs));
        });
        _ilut.portrait.shifts[row + 1] = _ilut.portrait.shifts[row] + p;
        indices[p - 1] = row;
    }

    void sort_by_indices(const size_t row) {
        const J begin = _ilut.portrait.shifts[row];
        const J end = _ilut.portrait.shifts[row + 1];
        auto values = std::ranges::subrange{ std::next(_ilut.values.begin(), begin), std::next(_ilut.values.begin(), end) };
        auto indices = std::ranges::subrange{ std::next(_ilut.portrait.indices.begin(), begin),
                                              std::next(_ilut.portrait.indices.begin(), end) };
        std::ranges::sort(std::ranges::views::zip(indices, values),
                          [](const auto& lhs, const auto& rhs) { return std::get<0>(lhs) < std::get<0>(rhs); });
        _diagonal_shift[row] = _ilut.portrait.shift(row, row);
    }

    void compute(metamath::linear::sparse_matrix<T, I, J>&& matrix, const floating_point_t tau, const J p) {
        _ilut.portrait.indices.resize((p + 1) * matrix.rows(), 0); // +1 for additional memory usage
        _ilut.values.resize((p + 1) * matrix.rows(), entity_t{});

        for (const size_t row : std::ranges::iota_view{ 0zu, matrix.rows() }) {
            const floating_point_t norm = tau * row_norm(matrix, row);
            copy_row(matrix, row);
            factorize(row);
            // eliminate_zeroes(i, norm);
            const T diagonal_element = T{ 1 } / _ilut.values[_diagonal_shift[row]];
            if (_ilut.portrait.non_zeros(row) > p) {
                _ilut.values[_diagonal_shift[row]] = entity_t{};
                sort_by_values(row, p);
                sort_by_indices(row);
            }
            _ilut.values[_diagonal_shift[row]] = diagonal_element;
        }
        _ilut.portrait.indices.resize(_ilut.non_zeros());
        _ilut.portrait.indices.shrink_to_fit();
        _ilut.values.resize(_ilut.non_zeros());
        _ilut.values.shrink_to_fit();
    }

  public:
    explicit ilut_preconditioner(metamath::linear::sparse_matrix<T, I, J>&& matrix, const floating_point_t tau = 1e-12,
                                 const J p = 80)
        : _ilut{ matrix.rows(), matrix.cols() }, _diagonal_shift(matrix.cols()) {
        if (matrix.rows() != matrix.cols())
            throw std::invalid_argument{ "ILUT preconditioner requires a square matrix." };
        if (tau <= 0)
            throw std::invalid_argument{ "ILUT preconditioner requires tau > 0." };
        if (p < 2)
            throw std::invalid_argument{ "ILUT preconditioner requires p >= 2." };
        validate_sparse_matrix(matrix);
        compute(std::move(matrix), tau, p);
    }

    std::vector<entity_t> solve(const std::vector<entity_t>& rhs) const override {
        if (rhs.size() != matrix().cols())
            throw std::invalid_argument{ "ILUT preconditioner requires rhs vector of the same size as the matrix." };

        std::vector<entity_t> result = rhs;

        for (const size_t i : std::ranges::iota_view{ 0zu, rhs.size() })
            for (const size_t s : std::ranges::iota_view{ _ilut.portrait.shifts[i], _diagonal_shift[i] }) {
                const size_t k = _ilut.portrait.indices[s];
                result[i] -= _ilut.values[s] * result[k];
            }

        for (const size_t i : std::ranges::iota_view{ 0zu, rhs.size() } | std::views::reverse) {
            for (const size_t s : std::ranges::iota_view{ _diagonal_shift[i] + 1, _ilut.portrait.shifts[i + 1] }) {
                const size_t j = _ilut.portrait.indices[s];
                result[i] -= _ilut.values[s] * result[j];
            }
            result[i] *= _ilut.values[_diagonal_shift[i]];
        }

        return result;
    }

    const metamath::linear::sparse_matrix<T, I, J>& matrix() const noexcept {
        return _ilut;
    };
};

} // namespace nonlocal::slae
