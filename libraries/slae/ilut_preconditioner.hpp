#pragma once

#include "preconditioner_base.hpp"

#include <metamath/linear/fixed_matrix.hpp>
#include <metamath/linear/sparse_matrix.hpp>
#include <metamath/types/traits.hpp>
#include <metamath/utils/operators.hpp>

#include <iostream>
#include <map>
#include <vector>

namespace nonlocal::slae {

template<class T, std::integral I, std::integral J>
class ilut_preconditioner final : public preconditioner_base<T> {
    using typename preconditioner_base<T>::entity_t;
    using typename preconditioner_base<T>::floating_point_t;

    metamath::linear::sparse_matrix<T, I, J> _ilut;
    std::vector<J> _diagonal_shift;

    static constexpr T Epsilon = std::numeric_limits<T>::epsilon();

    floating_point_t copy_row(const metamath::linear::sparse_matrix<T, I, J>& matrix, const size_t row) {
        floating_point_t norm = 0;
        J& shift = _ilut.portrait.shifts[row + 1];

        size_t origin_shift = matrix.portrait.shifts[row];
        const size_t start_col = matrix.portrait.indices[origin_shift];
        for (const size_t col : std::ranges::iota_view{ start_col, row + 1 }) { // fill L part
            if (matrix.portrait.indices[origin_shift] == col) {
                norm += metamath::functions::power<2>(matrix.values[origin_shift]);
                _ilut.values[shift] = matrix.values[origin_shift];
                ++origin_shift;
            }
            _ilut.portrait.indices[shift] = col;
            ++shift;
        }

        _diagonal_shift[row] = origin_shift - 1;

        size_t origin_shift_prev_row = row != 0 ? _diagonal_shift[row - 1] + 1 : matrix.portrait.shifts[row];
        while (origin_shift < matrix.portrait.shifts[row + 1]) { // fill U part
            if (origin_shift_prev_row < matrix.portrait.shifts[row] &&
                matrix.portrait.indices[origin_shift_prev_row] < matrix.portrait.indices[origin_shift]) {
                _ilut.portrait.indices[shift] = matrix.portrait.indices[origin_shift_prev_row];
                ++origin_shift_prev_row;
            } else {
                norm += metamath::functions::power<2>(matrix.values[origin_shift]);
                _ilut.portrait.indices[shift] = matrix.portrait.indices[origin_shift];
                _ilut.values[shift] = matrix.values[origin_shift];
                ++origin_shift;
            }
            ++shift;
        }

        while (origin_shift_prev_row < matrix.portrait.shifts[row]) { // fill remaining U cols
            _ilut.portrait.indices[shift] = matrix.portrait.indices[origin_shift_prev_row];
            ++origin_shift_prev_row;
            ++shift;
        }

        return std::sqrt(norm);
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

    void compute(metamath::linear::sparse_matrix<T, I, J>&& matrix, const floating_point_t tau, const J p) {
        _ilut.portrait.indices.resize((p + 1) * matrix.rows(), 0); // +1 for additional memory usage
        _ilut.values.resize((p + 1) * matrix.rows(), entity_t{});

        for (const size_t row : std::ranges::iota_view{ 0zu, matrix.rows() }) {
            std::cout << "row = " << row << std::endl;
            const floating_point_t norm = tau * copy_row(matrix, row);

            std::cout << "row copied" << std::endl;

            for (const J sk : std::ranges::iota_view{ _ilut.portrait.shifts[row], _diagonal_shift[row] }) {
                if (_ilut.values[sk] <= Epsilon)
                    continue;
                const I k = _ilut.portrait.indices[sk];
                _ilut.values[sk] *= _ilut.values[_diagonal_shift[k]];
                for (const J sj : std::ranges::iota_view{ _diagonal_shift[k] + 1, _ilut.portrait.shifts[k + 1] }) {
                    const I j = _ilut.portrait.indices[sj];
                    _ilut(row, j) -= _ilut.values[sk] * _ilut.values[sj]; // TODO: optimize access to _ilut(row, j)
                }
            }

            std::cout << "row factorized" << std::endl;

            eliminate_zeroes(row, norm);

            std::cout << "zeroes eliminated" << std::endl;

            const T diagonal_element = T{ 1 } / _ilut.values[_diagonal_shift[row]];
            if (_ilut.portrait.non_zeros(row) > p) {
                const J begin = _ilut.portrait.shifts[row];
                const J end = _ilut.portrait.shifts[row + 1];
                auto values = std::ranges::subrange{ std::next(_ilut.values.begin(), begin), ///
                                                     std::next(_ilut.values.begin(), end)};  ///
                auto indices = std::ranges::subrange{ std::next(_ilut.portrait.indices.begin(), begin),
                                                      std::next(_ilut.portrait.indices.begin(), end) };
                auto zip_values_pivot = std::ranges::views::zip(values, indices);
                std::ranges::nth_element(zip_values_pivot, std::next(zip_values_pivot.begin(), p - 1), std::greater{},
                                         [](const auto& pair) { return std::abs(pair.first); });

                indices[p] = row;

                values = std::ranges::subrange{ std::next(_ilut.values.begin(), begin), std::next(_ilut.values.begin(), p) };
                indices = std::ranges::subrange{ std::next(_ilut.portrait.indices.begin(), begin),
                                                 std::next(_ilut.portrait.indices.begin(), p) };
                auto zip_indices_pivot = std::ranges::views::zip(indices, values);
                std::ranges::sort(zip_indices_pivot, std::less{}, [](const auto& pair) { return pair.first; });

                _diagonal_shift[row] = _ilut.portrait.shift(row, row);
            }

            std::cout << "sorted" << std::endl;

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
