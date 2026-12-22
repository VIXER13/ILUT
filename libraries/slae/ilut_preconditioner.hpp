#pragma once

#include "preconditioner_base.hpp"

#include <metamath/linear/fixed_matrix.hpp>
#include <metamath/linear/sparse_matrix.hpp>
#include <metamath/types/traits.hpp>
#include <metamath/utils/operators.hpp>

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

    floating_point_t fill_vector_and_calc_norm(std::vector<entity_t>& w, const metamath::linear::sparse_matrix<T, I, J>& matrix,
                                               const size_t row) {
        floating_point_t norm = 0;
        for (const size_t s : matrix.portrait.shifts_range(row)) {
            const size_t col = matrix.portrait.indices[s];
            w[col] = matrix.values[s];
            norm += metamath::functions::power<2>(matrix.values[s]);
        }
        return std::sqrt(norm);
    }

    void compute(metamath::linear::sparse_matrix<T, I, J>&& matrix, const floating_point_t tau, const J p) {
        _ilut.portrait.indices.resize(p * matrix.rows(), 0);
        _ilut.values.resize(p * matrix.rows(), entity_t{});

        size_t last_col = 1;
        std::vector<I> indices;
        indices.reserve(matrix.cols());
        std::vector<entity_t> w(matrix.cols());
        for (const size_t row : std::ranges::iota_view{ 0zu, matrix.rows() }) {
            indices.clear();
            const size_t first_col_shift = matrix.portrait.shifts[row];
            const size_t last_col_shift = matrix.portrait.shifts[row + 1] - 1;
            const size_t first_col = matrix.portrait.indices[first_col_shift];
            last_col = std::max(last_col - 1, size_t(matrix.portrait.indices[last_col_shift])) + 1;
            std::fill(std::next(w.begin(), first_col), std::next(w.begin(), last_col), entity_t{});
            const floating_point_t norm = tau * fill_vector_and_calc_norm(w, matrix, row);

            for (const size_t k : std::ranges::iota_view{ first_col, row }) {
                if (std::abs(w[k]) <= Epsilon)
                    continue;
                w[k] *= _ilut.values[_diagonal_shift[k]];
                for (const size_t s : std::ranges::iota_view{ _diagonal_shift[k] + 1, _ilut.portrait.shifts[k + 1] }) {
                    const size_t col = _ilut.portrait.indices[s];
                    w[col] -= w[k] * _ilut.values[s];
                }
            }

            for (const size_t col : std::ranges::iota_view{ first_col, last_col })
                if (row != col && std::abs(w[col]) > norm)
                    indices.push_back(col);

            const auto sort_predicate = [&w](const size_t a, const size_t b) noexcept { return std::abs(w[a]) > std::abs(w[b]); };
            std::sort(indices.begin(), indices.end(), sort_predicate);
            indices.resize(std::min(p - 1, indices.size()));
            indices.push_back(row); // diagonal element
            std::sort(indices.begin(), indices.end());

            _ilut.portrait.shifts[row + 1] = _ilut.portrait.shifts[row];
            for (const size_t col : indices) {
                _ilut.portrait.indices[_ilut.portrait.shifts[row + 1]] = col;
                if (row != col) {
                    _ilut.values[_ilut.portrait.shifts[row + 1]] = w[col];
                } else {
                    _diagonal_shift[row] = _ilut.portrait.shifts[row + 1];
                    _ilut.values[_diagonal_shift[row]] = T{ 1 } / w[col]; // inverse diagonal element
                }
                ++_ilut.portrait.shifts[row + 1];
            }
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
