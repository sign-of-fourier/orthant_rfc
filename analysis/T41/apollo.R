# T41: Apollo error-components mixed logit, the closest standard approximation to the correlated-error model.
# Tastes: normal per respondent (inter draws). In-the-moment shared shocks: one normal per brand level, flavor level
# and pack level per choice (intra draws), scaled by s_brand, s_flavor, s_pack; plus the logit's own Gumbel error.
#   Rscript apollo.R wide.csv out_prefix n_inter n_intra n_cores
args <- commandArgs(TRUE)
f <- args[1]; out <- args[2]
n_inter <- as.integer(args[3]); n_intra <- as.integer(args[4]); n_cores <- as.integer(args[5])
suppressMessages(library(apollo))
database <- read.csv(f)
cat(sprintf("%d choices, %d respondents; draws %d inter x %d intra\n", nrow(database), length(unique(database$resp)),
            n_inter, n_intra))
apollo_initialise()
apollo_control <- list(modelName = "t41_apollo", modelDescr = "error components", indivID = "resp", mixing = TRUE,
                       nCores = n_cores, outputDirectory = dirname(out))
K <- 12
tastes <- c(paste0("b", 2:6), paste0("f", 2:6), "p", "price", "none")
apollo_beta <- c(setNames(rep(0, length(tastes)), paste0("mu_", tastes)),
                 setNames(rep(0.1, length(tastes)), paste0("sd_", tastes)),
                 s_brand = 0.3, s_flavor = 0.3, s_pack = 0.3)
apollo_beta["mu_price"] <- -1
apollo_fixed <- c()
apollo_draws <- list(interDrawsType = "mlhs", interNDraws = n_inter, interNormDraws = paste0("d_", tastes),
                     intraDrawsType = "mlhs", intraNDraws = n_intra,
                     intraNormDraws = c(paste0("eb", 1:6), paste0("ef", 1:6), paste0("ep", 1:2)))
eval(parse(text = c("apollo_randCoeff <- function(apollo_beta, apollo_inputs) {", "  rc <- list()",
                    sprintf("  rc[['B_%s']] <- mu_%s + sd_%s * d_%s", tastes, tastes, tastes, tastes),
                    "  return(rc)", "}")))
apollo_inputs <- apollo_validateInputs()
# Utilities written out as code (no get()): Apollo pre-processes and splits the data across cores, so every variable
# must appear by name in the function body.
uk <- sapply(1:K, function(k) {
  terms <- c(sprintf("B_price * price_%d", k), sprintf("B_p * (pack_%d == 2)", k),
             sprintf("B_b%d * (brand_%d == %d)", 2:6, k, 2:6), sprintf("B_f%d * (flavor_%d == %d)", 2:6, k, 2:6),
             sprintf("s_brand * eb%d * (brand_%d == %d)", 1:6, k, 1:6),
             sprintf("s_flavor * ef%d * (flavor_%d == %d)", 1:6, k, 1:6),
             sprintf("s_pack * ep%d * (pack_%d == %d)", 1:2, k, 1:2))
  sprintf("  V[['a%d']] <- %s", k, paste(terms, collapse = " + "))
})
body <- c("apollo_probabilities <- function(apollo_beta, apollo_inputs, functionality = 'estimate') {",
          "  apollo_attach(apollo_beta, apollo_inputs)", "  on.exit(apollo_detach(apollo_beta, apollo_inputs))",
          "  V <- list()", uk, "  V[['a13']] <- B_none",
          "  mnl_settings <- list(alternatives = setNames(1:13, paste0('a', 1:13)), avail = 1, choiceVar = choice, utilities = V)",
          "  P <- list()", "  P[['model']] <- apollo_mnl(mnl_settings, functionality)",
          "  P <- apollo_avgIntraDraws(P, apollo_inputs, functionality)",
          "  P <- apollo_panelProd(P, apollo_inputs, functionality)",
          "  P <- apollo_avgInterDraws(P, apollo_inputs, functionality)",
          "  P <- apollo_prepareProb(P, apollo_inputs, functionality)", "  return(P)", "}")
eval(parse(text = body))
t0 <- Sys.time()
model <- apollo_estimate(apollo_beta, apollo_fixed, apollo_probabilities, apollo_inputs,
                         estimate_settings = list(writeIter = FALSE, hessianRoutine = "none", printLevel = 2))
est <- model$estimate
write.csv(data.frame(name = names(est), est = est), paste0(out, "_coef.csv"), row.names = FALSE)
print(est[c("s_brand", "s_flavor", "s_pack")])
v <- c(est["s_brand"]^2, est["s_flavor"]^2, est["s_pack"]^2, pi^2 / 6)
cat("variance shares brand / flavor / pack / own:", round(v / sum(v), 3), "\n")
cat(sprintf("seconds %.1f\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))
