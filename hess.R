

## Hessian of Phi_d(b; R) with respect to the n = d(d-1)/2 correlations
## Cases by index overlap of pairs P, Q:
##   A  disjoint     -> phi_4 * Phi_{d-4}
##   B  shared index -> d/db_i [ phi_3 * Phi_{d-3} ]
##   C  same pair    -> d^2/db_i db_j [ phi_2 * G ]
## Equicorrelated R: every Schur complement is equicorrelated, so the orthant
## backend drops to 1-D quadrature automatically.

library(mvtnorm)

## ---------- orthant backend ----------
is_equicorr <- function(S, tol = 1e-12) {
  k <- nrow(S); if (k < 2) return(TRUE)
  v <- diag(S); o <- S[upper.tri(S)]
  diff(range(v)) < tol && diff(range(o)) < tol && o[1] >= -tol
}

pmvn <- function(a, S) {
  k <- length(a)
  if (k == 0) return(1)
  if (k == 1) return(pnorm(a / sqrt(S[1, 1])))
  if (is_equicorr(S)) {                      # one-factor 1-D integral
    v <- S[1, 1]; r <- S[1, 2] / v; c <- a / sqrt(v)
    f <- function(z) {
      t <- (c - sqrt(r) * matrix(z, k, length(z), byrow = TRUE)) / sqrt(1 - r)
      dnorm(z) * apply(pnorm(t), 2, prod)
    }
    return(integrate(f, -Inf, Inf, rel.tol = 1e-11)$value)
  }
  as.numeric(pmvnorm(upper = a, sigma = S, algorithm = Miwa(steps = 256)))
}

## Condition N(0, S) on coordinates idx at x[idx]; return the rest
cond <- function(x, S, idx) {
  rest <- setdiff(seq_along(x), idx)
  K <- S[rest, idx, drop = FALSE] %*% solve(S[idx, idx, drop = FALSE])
  list(a = x[rest] - drop(K %*% x[idx]),
       S = S[rest, rest, drop = FALSE] - K %*% S[idx, rest, drop = FALSE],
       K = K)
}

## Gradient and Hessian of Phi_k(a; S) in a (covariance form, non-unit variances)
gradPhi <- function(a, S) {
  if (length(a) == 0) return(numeric(0))
  vapply(seq_along(a), function(r) {
    cc <- cond(a, S, r)
    dnorm(a[r], 0, sqrt(S[r, r])) * pmvn(cc$a, cc$S)
  }, numeric(1))
}

hessPhi <- function(a, S) {
  k <- length(a); H <- matrix(0, k, k)
  for (r in seq_len(k)) {
    cc <- cond(a, S, r); dr <- dnorm(a[r], 0, sqrt(S[r, r]))
    H[r, r] <- -(a[r] / S[r, r]) * dr * pmvn(cc$a, cc$S) -
               dr * sum(cc$K[, 1] * gradPhi(cc$a, cc$S))
  }
  if (k > 1) for (r in 1:(k - 1)) for (q in (r + 1):k) {
    idx <- c(r, q); cc <- cond(a, S, idx)
    H[r, q] <- H[q, r] <- dmvnorm(a[idx], sigma = S[idx, idx]) * pmvn(cc$a, cc$S)
  }
  H
}

## ---------- first derivative (Plackett) ----------
dPhi_drho <- function(b, R, P) {
  cc <- cond(b, R, P)
  dmvnorm(b[P], sigma = R[P, P]) * pmvn(cc$a, cc$S)
}

## ---------- second-derivative cases ----------
caseA <- function(b, R, P, Q) {                 # disjoint pairs
  S <- c(P, Q); cc <- cond(b, R, S)
  dmvnorm(b[S], sigma = R[S, S]) * pmvn(cc$a, cc$S)
}

caseB <- function(b, R, i, j, m) {              # pairs (i,j), (i,m)
  T <- c(i, j, m); cc <- cond(b, R, T)
  u <- solve(R[T, T], b[T])
  dmvnorm(b[T], sigma = R[T, T]) *
    (-u[1] * pmvn(cc$a, cc$S) - sum(cc$K[, 1] * gradPhi(cc$a, cc$S)))
}

caseC <- function(b, R, i, j) {                 # same pair (i,j)
  T <- c(i, j); A <- R[T, T]; cc <- cond(b, R, T)
  P <- solve(A); u <- drop(P %*% b[T])
  f   <- dmvnorm(b[T], sigma = A)
  fh  <- -f * u[1]; fk <- -f * u[2]
  fhk <-  f * (u[1] * u[2] - P[1, 2])           # = d phi2 / d rho (density-level Plackett)
  G  <- pmvn(cc$a, cc$S)
  gG <- gradPhi(cc$a, cc$S); HG <- hessPhi(cc$a, cc$S)
  Gi  <- -sum(cc$K[, 1] * gG)
  Gj  <- -sum(cc$K[, 2] * gG)
  Gij <- drop(t(cc$K[, 1]) %*% HG %*% cc$K[, 2])
  fhk * G + fh * Gj + fk * Gi + f * Gij
}

corr_hessian <- function(b, R) {
  pairs <- t(combn(length(b), 2)); n <- nrow(pairs)
  H <- matrix(0, n, n,
              dimnames = list(apply(pairs, 1, paste, collapse = ""),
                              apply(pairs, 1, paste, collapse = "")))
  for (p in 1:n) for (q in p:n) {
    P <- pairs[p, ]; Q <- pairs[q, ]; sh <- intersect(P, Q)
    H[p, q] <- H[q, p] <-
      if (length(sh) == 0) caseA(b, R, P, Q)
      else if (length(sh) == 2) caseC(b, R, P[1], P[2])
      else caseB(b, R, sh, setdiff(P, sh), setdiff(Q, sh))
  }
  H
}

## ---------- evaluate ----------
d   <- 5
rho <- 0.35
R   <- (1 - rho) * diag(d) + rho
b   <- c(0.2, -0.3, 0.5, 0.0, 0.4)

H <- corr_hessian(b, R)
print(round(H, 6))
cat("\nd2 Phi / d rho^2 (common rho) =", sum(H), "\n")

## ---------- check: central differences of the analytic Plackett gradient ----------
fd_hessian <- function(b, R, h = 1e-4) {
  pairs <- t(combn(length(b), 2)); n <- nrow(pairs); Hf <- matrix(0, n, n)
  for (q in 1:n) {
    E <- matrix(0, length(b), length(b)); E[pairs[q, 1], pairs[q, 2]] <- E[pairs[q, 2], pairs[q, 1]] <- 1
    gp <- sapply(1:n, function(p) dPhi_drho(b, R + h * E, pairs[p, ]))
    gm <- sapply(1:n, function(p) dPhi_drho(b, R - h * E, pairs[p, ]))
    Hf[, q] <- (gp - gm) / (2 * h)
  }
  Hf
}
b
Hf <- fd_hessian(b, R)

cat("max |H - H_fd| =", max(abs(H - Hf)), "\n")

## ---------- equicorrelated, equal thresholds: three-value closed forms ----------
be <- rep(0.3, d)
He <- corr_hessian(be, R)
b0 <- be[1]
cs <- function(s) list(r = rho / (1 + s * rho),
                       v = (1 - rho) * (1 + s * rho) / (1 + (s - 1) * rho),
                       m = s * rho * b0 / (1 + (s - 1) * rho))
eqS <- function(k, s) { p <- cs(s); p$v * ((1 - p$r) * diag(k) + p$r) }

c4 <- cs(4); HA <- dmvnorm(rep(b0, 4), sigma = R[1:4, 1:4]) *
  pmvn(rep(b0 - c4$m, d - 4), eqS(d - 4, 4))
c3 <- cs(3); a3 <- rep(b0 - c3$m, d - 3); S3 <- eqS(d - 3, 3)
HB <- -dmvnorm(rep(b0, 3), sigma = R[1:3, 1:3]) / (1 + 2 * rho) *
  (b0 * pmvn(a3, S3) + rho * (d - 3) * gradPhi(a3, S3)[1])
c2 <- cs(2); a2 <- rep(b0 - c2$m, d - 2); S2 <- eqS(d - 2, 2)
DG <- sum(gradPhi(a2, S2)); D2G <- sum(hessPhi(a2, S2))
HC <- dmvnorm(c(b0, b0), sigma = R[1:2, 1:2]) *
  ((rho / (1 - rho^2) + b0^2 / (1 + rho)^2) * pmvn(a2, S2) +
   2 * rho * b0 / (1 + rho)^2 * DG + (rho / (1 + rho))^2 * D2G)

cat("\nEqual-threshold check:\n")
cat(sprintf("  H_A closed %.8f  general %.8f\n", HA, He["12", "34"]))
cat(sprintf("  H_B closed %.8f  general %.8f\n", HB, He["12", "13"]))
cat(sprintf("  H_C closed %.8f  general %.8f\n", HC, He["12", "12"]))
w <- c(C = choose(d, 2), B = 6 * choose(d, 3), A = 6 * choose(d, 4))
cat(sprintf("  d2Phi/drho2: weights %.8f  sum(H) %.8f\n",
            w["C"] * HC + w["B"] * HB + w["A"] * HA, sum(He)))












n<-5

k<-runif(n)-.6
#k<-rep(0, n)
rho<-.6
m<- k
vcv<-matrix(runif(n^2)-.2, n, n)
vcv<-vcv %*% t(vcv)
#diag(vcv)<-diag(vcv)+3
vcv<-diag(1/sqrt(diag(vcv))) %*% vcv %*% diag(1/sqrt(diag(vcv)))


library(EQL)


gh_rule <- function(n, ngrid = 4000) {
  b    <- sqrt(2 * n + 1) + 2
  grid <- seq(-b, b, length.out = ngrid)
  H    <- as.numeric(hermite(grid, n, prob = TRUE))
  br   <- which(H[-1] * H[-length(H)] < 0)

  pt <- vapply(br, function(i)
          uniroot(function(z) hermite(z, n, prob = TRUE),
                  c(grid[i], grid[i + 1]), tol = .Machine$double.eps^0.75)$root,
          numeric(1))

  wx <- factorial(n) / (n^2 * as.numeric(hermite(pt, n - 1, prob = TRUE))^2)
  list(pt = pt, wx = wx)
}
m
r  <- gh_rule(15)     # <- run once
pt <- r$pt
wx <- r$wx

sum(wx)

orthant<-function(m, rho){
    S4<-0
    for(a in 1:length(pt)){
        S4<-S4 + prod(pnorm(-(sqrt(rho)*pt[a]-m)/sqrt(1-rho)))*wx[a]
    }
    S4
}

orthant(m, rho)

dx<-.01
X<-seq(-5, 5, dx)
S4<-0
for(a in 1:length(X)){
    S4<-S4 + dnorm(X[a]) * prod(pnorm((sqrt(rho)*X[a]-m)/sqrt(1-rho)))
}
S4*dx

N<-300

Z<-1:N
V<-1:N
Y<-1:N
X<-1:N
W<-1:N

for (z in 1:N){

    vcv<-matrix((runif(n^2)-.01)*2, n, n)
    vcv<-vcv %*% t(vcv)
    vcv<-diag(1/sqrt(diag(vcv))) %*% vcv %*% diag(1/sqrt(diag(vcv)))
    k<-(runif(n)-.05) * 3
    rho<-(sum(vcv)-sum(diag(vcv)))/(n^2-n)
    rvcv<-matrix(rho, n, n)

    diag(vcv)<-1
    diag(rvcv)<-1
#eigen(rvcv)$values[n]

    E<-vcv-rvcv

    H<-corr_hessian(k, rvcv)

    second_order<-0
    ct<-1
    drv<-0
    d_hat<-0
    for(a in 1:(n-1)){
        for(b in (a+1):n){
            mu<-c(rvcv[-c(a, b), c(a, b)] %*% solve(rvcv[c(a, b), c(a, b)]) %*% k[c(a, b)])
            S<-rvcv[-c(a, b), -c(a, b)] - rvcv[-c(a, b), c(a, b)] %*% solve(rvcv[c(a, b), c(a, b)]) %*% rvcv[c(a, b), -c(a, b)]

            S_hat<-diag(1/sqrt(diag(S))) %*% S %*% diag(1/sqrt(diag(S)))
            k_hat<-diag(1/sqrt(diag(S))) %*% (m[-c(a, b)] - mu)
            de<-1
            for(d in 1:(n-1)){
                for(e in (d+1):n){
                     second_order<-second_order + H[ct,de]*E[a,b]*E[d,e]
                     de<-de+1
                }
            }
            ct<-ct+1


#            drv<-drv+dmvnorm(k[c(a, b)], rep(0, 2), vcv[c(a, b),c(a, b)])*pmvnorm(upper=k[-c(a, b)], mean=mu, sigma=S)[1]*E[a,b]
            d_hat<-d_hat+dmvnorm(k[c(a, b)], rep(0, 2), vcv[c(a, b),c(a, b)])*orthant(k_hat, S_hat[1,2])*E[a,b]
        }
    }
#    drv
#    d_hat

    m<-k
    spec<-vcv
    diag(spec)<-0
    p1<-dnorm(m)/pnorm(m)
    prod(pnorm(m))*(1 + p1 %*% spec %*% p1/2)   
    X[z]<- prod(pnorm(m))*(1 + p1 %*% spec %*% p1/2)   
    Y[z]<-pmvnorm(upper=k, mean=rep(0, n), sigma=vcv)[1]
    #pmvnorm(upper=k, mean=rep(0, n), sigma=rvcv)[1]
    Z[z]<-pmvnorm(upper=k, mean=rep(0, n), sigma=rvcv)[1]
    V[z]<-pmvnorm(upper=k, mean=rep(0, n), sigma=rvcv)[1]+d_hat+second_order
    W[z]<-orthant(k, rho)+d_hat

}

par(mfrow=c(2,2))
plot(Y, Z)
lines(c(0,1), c(0,1))
plot(Y, V)
lines(c(0,1), c(0,1))
plot(Y, X)
lines(c(0,1), c(0,1))
plot(Z, W)
lines(c(0,1), c(0,1))








