setwd("~/Desktop/AI Images and Negative Credulity/")

library(tidyverse)
library(readxl)
library(lme4)
library(lmerTest)
library(car)
library(emmeans)
library(MuMIn)
library(readr)
library(dplyr)
library(stringr)

# Clean data ------------------------------------------------------------

df <- read_csv("Data_Cleaned.csv", show_col_types = FALSE) %>%
  mutate(
    # Remove invisible characters and convert Navarrete items to numeric
    across(
      starts_with("Navarrete_"),
      ~ as.numeric(trimws(gsub("\u200e", "", as.character(.x))))),
    
    # Calculate existing questionnaire composites
    AI_Attitudes = rowMeans(
      pick(all_of(paste0("AI_Attitudes_", 1:4))),
      na.rm = FALSE),
    Disgust_Total = rowMeans(
      pick(all_of(paste0("Tybur_", 1:6))),
      na.rm = FALSE),
    Threat_Sensitivity = rowMeans(
      pick(all_of(paste0("Threat_", 1:5))),
      na.rm = FALSE),
    Dangerous_World_Belief = rowMeans(
      pick(all_of(paste0("Navarrete_", 1:3))),
      na.rm = FALSE),
    
    # Recode AI experience item 1
    AI_Experience_1_num = case_when(
      AI_Experience_1 == "Never" ~ 1,
      AI_Experience_1 == "Occasionally" ~ 2,
      AI_Experience_1 == "Less than half the time" ~ 3,
      AI_Experience_1 == "More than half the time" ~ 4,
      AI_Experience_1 == "Always" ~ 5,
      TRUE ~ NA_real_),
    
    # Recode AI experience item 2
    AI_Experience_2_num = case_when(
      AI_Experience_2 == "Never" ~ 1,
      AI_Experience_2 == "Rarely (tried it once or twice)" ~ 2,
      AI_Experience_2 == "Occasionally (monthly)" ~ 3,
      AI_Experience_2 == "Frequently (weekly)" ~ 4,
      AI_Experience_2 == "Daily" ~ 5,
      TRUE ~ NA_real_),
    
    # Recode AI experience item 3
    AI_Experience_3_num = case_when(
      str_detect(AI_Experience_3, "^Not at all") ~ 1,
      str_detect(AI_Experience_3, "^A little") ~ 2,
      str_detect(AI_Experience_3, "^Moderately") ~ 3,
      str_detect(AI_Experience_3, "^Thoroughly") ~ 4,
      str_detect(AI_Experience_3, "^Extensively") ~ 5,
      TRUE ~ NA_real_),
    
    # Calculate AI experience composite from the recoded items
    AI_Experience = rowMeans(
      pick(
        AI_Experience_1_num,
        AI_Experience_2_num,
        AI_Experience_3_num),
      na.rm = FALSE))

df %>%
  summarise(
    across(
      c(
        AI_Attitudes,
        Disgust_Total,
        Threat_Sensitivity,
        Dangerous_World_Belief,
        AI_Experience
      ),
      list(
        Mean = ~ mean(.x, na.rm = TRUE),
        SD = ~ sd(.x, na.rm = TRUE),
        Missing = ~ sum(is.na(.x))
      )
    )
  )

# Demographic information ----------------------------------------------------
df %>%
  summarise(
    N = sum(!is.na(Age)),
    Mean = mean(Age, na.rm = TRUE),
    SD = sd(Age, na.rm = TRUE),
    Median = median(Age, na.rm = TRUE),
    Min = min(Age, na.rm = TRUE),
    Max = max(Age, na.rm = TRUE)
  )

demographic_vars <- c(
  "Gender",
  "Edu",
  "Ethnicity",
  "Income",
  "Religiosity"
)

demographic_tables <- lapply(demographic_vars, function(var) {
  df %>%
    count(category = .data[[var]], name = "n") %>%
    mutate(
      Variable = var,
      .before = 1
    ) %>%
    rename(Category = category)
})

demographic_table <- bind_rows(demographic_tables)

print(demographic_table, n = Inf)

# Prepare variables -------------------------------------------------------

df_long <- df %>%
  pivot_longer(
    cols = matches("_(Threat|NonThreat)$"),
    names_to = c("Image_Pair_ID", "Image_Valence"),
    names_pattern = "(.+)_(Threat|NonThreat)$",
    values_to = "Realism_Score"
  ) %>%
  mutate(
    Image_Pair_ID = factor(
      Image_Pair_ID,
      levels = c(
        "Arthropod", "Forest", "Fire", "Car", "Person",
        "Hallway", "Cliff", "River", "Toilet"
      )
    )
  )

covariates <- c(
  "Age", "AI_Experience", "AI_Attitudes",
  "Disgust_Total", "Threat_Sensitivity", "Dangerous_World_Belief"
)

required_columns <- c("ResponseId", "Image_Pair_ID", "Image_Valence",
                      "Realism_Score", covariates)

missing_columns <- setdiff(required_columns, names(df_long)) 
if (length(missing_columns) > 0) {
  stop("Missing expected columns: ", paste(missing_columns, collapse = ", "))
}

df_model <- df_long %>%
  mutate(
    Participant_ID = factor(ResponseId),
    Image_Pair_ID = factor(Image_Pair_ID),
    # NonThreat is the reference level; the valence coefficient is Threat minus NonThreat.
    Image_Valence = factor(Image_Valence, levels = c("NonThreat", "Threat")),
    across(
      all_of(covariates),
      ~ as.numeric(as.character(.x))
    )
  ) %>%
  # Center covariates on the analysis sample, so zero represents the sample mean.
  mutate(across(
    all_of(covariates),
    ~ .x - mean(.x, na.rm = TRUE),
    .names = "{.col}_c"
  )) %>%
  drop_na(
    Realism_Score, Participant_ID, Image_Pair_ID, Image_Valence,
    Age_c, AI_Experience_c, AI_Attitudes_c,
    Disgust_Total_c, Threat_Sensitivity_c, Dangerous_World_Belief_c
  )

# Basic descriptive statistics by image valence
df_long %>%
  group_by(Image_Valence) %>%
  summarise(
    N = sum(!is.na(Realism_Score)),
    Mean = mean(Realism_Score, na.rm = TRUE),
    SD = sd(Realism_Score, na.rm = TRUE),
    .groups = "drop"
  )

df_long %>%
  group_by(Image_Pair_ID, Image_Valence) %>%
  summarise(
    N = sum(!is.na(Realism_Score)),
    Mean = mean(Realism_Score, na.rm = TRUE),
    SD = sd(Realism_Score, na.rm = TRUE),
    .groups = "drop"
  )


# Sum contrasts for category make Type III category-related tests average across
# categories/levels rather than depend on a single reference category.
contrasts(df_model$Image_Pair_ID) <- contr.sum(nlevels(df_model$Image_Pair_ID))



# Primary linear mixed-effects model --------------------------------------
# Image_Valence uses treatment coding: NonThreat is the reference level.
# Image_Valence:Image_Pair_ID tests whether the Threat-vs-NonThreat difference
# varies by image category. 
model_robust <- lmer(Realism_Score ~ Image_Valence * Image_Pair_ID + (1 | Participant_ID),
  data = df_model,
  REML = TRUE,
  control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 100000))
)

# Map contrast column numbers to category labels
data.frame(
  Coefficient = paste0("Image_Pair_ID", 1:8),
  Image_Category = levels(df_model$Image_Pair_ID)[1:8]
)

print(summary(model_robust))

print(anova(model_robust, type = 3, ddf = "Satterthwaite"))

#CONVERGENCE / SINGULARITY CHECK
print(model_robust@optinfo$conv$lme4$messages)
print(isSingular(model_robust, tol = 1e-4))

#RANDOM-EFFECT VARIANCES / CORRELATIONS
print(VarCorr(model_robust))

#MARGINAL AND CONDITIONAL R-SQUARED
print(r.squaredGLMM(model_robust))

# Optional collinearity check. This is a rough diagnostic, not a substitute for
# checking the correlations and definitions of the predictors.
model_vif <- lm(
  Trial_Realism_Score ~ Image_Valence + Image_Pair_ID + Age_c +
    Religiosity_c + AI_Experience_c + AI_Attitudes_c + Disgust_Total_c +
    Threat_Sensitivity_c + Dangerous_World_Belief_c,
  data = df_model
)
#VIF (fixed-effects-only diagnostic model) 
print(car::vif(model_vif))

# Estimated marginal means and contrasts -------------------------------
emm_valence <- emmeans(model_robust, ~ Image_Valence)
print(emm_valence)
print(contrast(emm_valence, method = "revpairwise", adjust = "tukey"))

# Category-specific contrasts. Holm adjustment controls family-wise error across
# the nine Threat-vs-NonThreat comparisons.
emm_category <- emmeans(model_robust, ~ Image_Valence | Image_Pair_ID)
print(emm_category)
print(contrast(emm_category, method = "pairwise", adjust = "tukey"))


# Save tidy output tables for reporting.
write.csv(as.data.frame(emm_valence), "EMMs_Overall_Valence.csv", row.names = FALSE)
write.csv(as.data.frame(emm_category), "EMMs_By_Image_Category.csv", row.names = FALSE)
write.csv(as.data.frame(category_contrasts), "Contrasts_By_Image_Category_Holm.csv", row.names = FALSE)
write.csv(as.data.frame(coef(summary(model_robust))), "Model_Fixed_Effects.csv", row.names = TRUE)

# 7. Figures -----------------------------------------------------------------
theme_apa <- theme_classic(base_size = 12) +
  theme(
    axis.title = element_text(face = "bold", color = "black"),
    axis.text = element_text(color = "black"),
    legend.title = element_text(face = "bold"),
    strip.background = element_rect(fill = "grey95", color = "black"),
    strip.text = element_text(face = "bold")
  )

# Figure 2: Model-adjusted means by category and valence.
# The plotted intervals are confidence intervals for the estimated means.
df_emm_plot <- as.data.frame(emm_category)
fig_category <- ggplot(
  df_emm_plot,
  aes(x = Image_Pair_ID, y = emmean, color = Image_Valence, group = Image_Valence)
) +
  geom_point(position = position_dodge(width = 0.45), size = 2.8) +
  geom_errorbar(
    aes(ymin = lower.CL, ymax = upper.CL),
    width = 0.15, position = position_dodge(width = 0.45)
  ) +
  scale_y_continuous(limits = c(0, 100), breaks = seq(0, 100, 20)) +
  labs(x = "Image category", y = "Realism Rating",
       color = "Image condition") +
  theme_apa +
  theme(axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "top")

ggsave("Figure2_Model_Adjusted_Means.png", fig_category, width = 8.5, height = 5.5, dpi = 300)

