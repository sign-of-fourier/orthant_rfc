# T41 capability benchmark: R's probit fitters on the T41 survey (long format: resp, task, alt, brand, flavor, pack,
# price, chosen; none rows have empty attributes).
#   Rscript rbench.R mlogit responses.csv out_prefix      # mlogit probit = TRUE, generic attributes, 13 alternatives
#   Rscript rbench.R mnp    responses.csv out_prefix      # MNP (Bayesian), 12 screen positions + none, generic attributes
args <- commandArgs(TRUE)
kind <- args[1]; f <- args[2]; out <- args[3]
n_draws <- if (length(args) > 3) as.integer(args[4]) else 10000
d <- read.csv(f, na.strings = c("", "NA"))
d$chid <- (d$resp - 1) * max(d$task) + d$task
none <- is.na(d$brand)
cat(sprintf("%d rows, %d choices, %d respondents\n", nrow(d), length(unique(d$chid)), length(unique(d$resp))))
t0 <- Sys.time()
if (kind == "mlogit") {
  suppressMessages(library(mlogit))
  vars <- c()
  for (b in c("Surge", "Apex", "Nova", "Bolt", "Rush")) { v <- paste0("b_", b); d[[v]] <- as.numeric(!none & d$brand == b); vars <- c(vars, v) }
  for (fl in c("Berry", "Citrus", "Mango", "Cherry", "Lime")) { v <- paste0("f_", fl); d[[v]] <- as.numeric(!none & d$flavor == fl); vars <- c(vars, v) }
  d$p500 <- as.numeric(!none & d$pack == "500ml can")
  d$price[none] <- 0
  d$none <- as.numeric(none)
  d$chosen <- d$chosen == 1
  md <- dfidx(d[, c("chid", "alt", "chosen", vars, "p500", "price", "none")], idx = list("chid", "alt"))
  fm <- as.formula(paste("chosen ~", paste(c(vars, "p500", "price", "none"), collapse = " + "), "| 0"))
  m <- mlogit(fm, data = md, probit = TRUE, print.level = 1)
  print(summary(m))
  write.csv(data.frame(name = names(coef(m)), est = coef(m)), paste0(out, "_coef.csv"), row.names = FALSE)
} else {
  suppressMessages(library(MNP))
  # MNP drops rows with unavailable alternatives, so products enter by screen position (12 + none), generic attributes
  vars <- c()
  for (b in c("Surge", "Apex", "Nova", "Bolt", "Rush")) { v <- paste0("b_", b); d[[v]] <- as.numeric(!none & d$brand == b); vars <- c(vars, v) }
  for (fl in c("Berry", "Citrus", "Mango", "Cherry", "Lime")) { v <- paste0("f_", fl); d[[v]] <- as.numeric(!none & d$flavor == fl); vars <- c(vars, v) }
  d$p500 <- as.numeric(!none & d$pack == "500ml can")
  d$price[none] <- 0
  vars <- c(vars, "p500", "price")
  K <- max(d$alt)
  d <- d[order(d$chid, d$alt), ]
  ch <- sort(unique(d$chid))
  labs <- c(paste0("p", 1:(K - 1)), "none")
  w <- data.frame(y = factor(labs[d$alt[d$chosen == 1]], levels = labs))
  cx <- list()
  for (k in 1:K) {
    sub <- d[d$alt == k, ]
    for (v in vars) w[[paste0(labs[k], "_", v)]] <- sub[[v]]
  }
  for (v in vars) cx[[v]] <- NULL
  cxl <- lapply(labs, function(l) as.call(c(as.name("cbind"), lapply(vars, function(v) as.name(paste0(l, "_", v))))))
  names(cxl) <- labs
  cxc <- as.call(c(as.name("list"), cxl))
  cat(sprintf("MNP: %d alternatives (positions), %d choices, %d draws\n", K, nrow(w), n_draws))
  m <- eval(bquote(mnp(y ~ 1, choiceX = .(cxc), cXnames = .(vars), data = w, base = "none", n.draws = .(n_draws),
                       p.var = 100, verbose = TRUE)))
  s <- summary(m)
  print(s$coef.table)
  write.csv(as.data.frame(s$coef.table), paste0(out, "_coef.csv"))
}
cat(sprintf("seconds %.1f\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))
